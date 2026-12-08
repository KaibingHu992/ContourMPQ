import copy
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")
pytest.importorskip("brevitas")
nn = torch.nn

from pilot_dual import quant_bl_marginal as quant  # noqa: E402
from pilot_dual.core_qa import (  # noqa: E402
    block_weight_parameter_counts,
    weight_only_average_bits,
)


class _ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(1, 3, bias=True)
        self.attn.proj = nn.Linear(3, 1, bias=True)
        self.mlp = nn.Module()
        self.mlp.lin1 = nn.Linear(1, 2, bias=True)
        self.mlp.lin2 = nn.Linear(2, 1, bias=True)


class _ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_ToyBlock()])

    def forward(self, images):
        values = images.permute(0, 2, 3, 1)
        for block in self.blocks:
            values = block.attn.proj(block.attn.qkv(values))
            values = values + block.mlp.lin2(torch.relu(block.mlp.lin1(values)))
        return values.permute(0, 3, 1, 2)


class _ToyPromptEncoder(nn.Module):
    def forward(self, points=None, boxes=None, masks=None):
        batch = boxes.shape[0]
        device = boxes.device
        return torch.zeros(batch, 1, 1, device=device), torch.zeros(
            batch, 1, 1, 1, device=device
        )

    def get_dense_pe(self):
        return torch.zeros(1, 1, 1, 1)


class _ToyMaskDecoder(nn.Module):
    def forward(
        self,
        image_embeddings,
        image_pe,
        sparse_prompt_embeddings,
        dense_prompt_embeddings,
        multimask_output=False,
    ):
        return image_embeddings, torch.zeros(
            image_embeddings.shape[0], 1, device=image_embeddings.device
        )


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_encoder = _ToyEncoder()
        self.prompt_encoder = _ToyPromptEncoder()
        self.mask_decoder = _ToyMaskDecoder()


def _toy_model():
    torch.manual_seed(17)
    model = _ToyModel().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.7, 0.7)
    return model


def _toy_loader():
    image = torch.linspace(-1.0, 1.0, 16).reshape(1, 1, 4, 4)
    bbox = torch.tensor([[0.0, 0.0, 3.0, 3.0]])
    return [{"image": image, "bbox": bbox}]


def test_source_metadata_merge_preserves_producing_commit():
    result = {"commit_sha": "run-commit"}
    quant._merge_source_metadata_preserving_run_commit(
        result, {"commit_sha": "source-commit", "source_repo_key": "ours"}
    )
    assert result["commit_sha"] == "run-commit"
    assert result["source_commit_sha"] == "source-commit"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (
            "bl_displacement_probe",
            "fp32_pseudo_boundary_mean_squared_normal_displacement",
        ),
        ("boundary_only_probe", "fp32_pseudo_boundary_logit_mse"),
        ("output_mse_probe", "fp32_global_logit_mse"),
    ],
)
def test_displacement_importance_objective_is_available_without_live_probe_metadata(
    mode, expected
):
    assert quant.displacement_importance_objective(mode) == expected


def test_displacement_importance_objective_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unsupported displacement probe mode"):
        quant.displacement_importance_objective("unknown")


def test_cached_displacement_metadata_survives_skipped_probe_computation():
    source = {
        "fisher_mode": "boundary_only_probe",
        "boundary_displacement": {
            "importance_objective": "fp32_pseudo_boundary_logit_mse",
            "cache_digest": "frozen-probe",
        },
    }
    metadata = quant.cached_displacement_metadata(source, "boundary_only_probe")
    assert metadata == source["boundary_displacement"]
    assert metadata is not source["boundary_displacement"]


def test_cached_displacement_metadata_rejects_cross_method_cache():
    source = {
        "fisher_mode": "output_mse_probe",
        "boundary_displacement": {
            "importance_objective": "fp32_global_logit_mse",
        },
    }
    with pytest.raises(ValueError, match="fisher mode mismatch"):
        quant.cached_displacement_metadata(source, "boundary_only_probe")


def test_identical_logits_have_zero_displacement_cost():
    logits = torch.randn(2, 1, 5, 7)
    slope = torch.ones_like(logits)
    band = torch.ones_like(logits, dtype=torch.bool)
    cost = quant.displacement_cost(logits, logits.clone(), slope, band, 1e-6)
    assert cost.item() == 0.0


def test_linear_logit_slope_has_delta_squared_over_c_squared_scaling():
    c = 2.5
    delta = 0.75
    x = torch.arange(9, dtype=torch.float32).view(1, 1, 1, 9)
    logits = (c * x).expand(1, 1, 5, 9).clone()
    slope = quant.sobel_logit_slope(logits)
    band = torch.zeros_like(logits, dtype=torch.bool)
    band[..., 1:-1] = True
    cost = quant.displacement_cost(
        logits, logits + delta, slope, band, floor=1e-6
    )
    assert cost.item() == pytest.approx(delta**2 / c**2, rel=1e-5, abs=1e-7)


def test_halving_slope_quadruples_displacement_cost():
    logits = torch.zeros(1, 1, 3, 3)
    quantized = torch.ones_like(logits)
    band = torch.ones_like(logits, dtype=torch.bool)
    cost_full = quant.displacement_cost(
        logits, quantized, torch.full_like(logits, 2.0), band, 1e-6
    )
    cost_half = quant.displacement_cost(
        logits, quantized, torch.full_like(logits, 1.0), band, 1e-6
    )
    assert cost_half.item() == pytest.approx(4.0 * cost_full.item())


def test_per_image_normalization_prevents_long_boundary_domination():
    fp32 = torch.zeros(2, 1, 2, 2)
    candidate = torch.zeros_like(fp32)
    candidate[0, 0, 0, 0] = 1.0
    candidate[1] = 3.0
    band = torch.zeros_like(fp32, dtype=torch.bool)
    band[0, 0, 0, 0] = True
    band[1] = True
    slope = torch.ones_like(fp32)
    cost = quant.displacement_cost(fp32, candidate, slope, band, 1e-6)
    assert cost.item() == pytest.approx((1.0 + 9.0) / 2.0)


def test_boundary_only_matches_plain_mse_inside_band():
    fp32 = torch.zeros(1, 1, 2, 3)
    candidate = torch.tensor([[[[1.0, 2.0, 9.0], [3.0, 9.0, 9.0]]]])
    band = torch.tensor([[[[1, 1, 0], [1, 0, 0]]]], dtype=torch.bool)
    cost = quant._probe_objective_cost(
        fp32, candidate, band, torch.ones_like(fp32), torch.tensor([1e-6]),
        "boundary_only_probe",
    )
    assert cost.item() == pytest.approx((1.0 + 4.0 + 9.0) / 3.0)


def test_global_mse_is_all_ones_weight_map_without_probability_curvature():
    fp32 = torch.tensor([[[[-10.0, 10.0], [0.0, 2.0]]]])
    delta = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    cost = quant._probe_objective_cost(
        fp32,
        fp32 + delta,
        torch.zeros_like(fp32, dtype=torch.bool),
        torch.zeros_like(fp32),
        torch.tensor([1e-6]),
        "output_mse_probe",
    )
    assert cost.item() == pytest.approx(delta.square().mean().item())


def test_pseudo_cache_does_not_read_any_mask_field():
    class GuardBatch(dict):
        def __getitem__(self, key):
            if key in {"mask", "mask_256"}:
                raise AssertionError("pseudo mode accessed a GT mask")
            return super().__getitem__(key)

    source = _toy_loader()[0]
    cache = quant.collect_displacement_probe_cache(
        _toy_model(),
        [GuardBatch(source)],
        torch.device("cpu"),
        max_batches=1,
        boundary_source="pseudo",
    )
    assert cache["image_count"] == 1


def test_empty_band_and_no_positive_slope_follow_counted_fallbacks():
    fp32 = torch.zeros(2, 1, 2, 2)
    candidate = torch.tensor(
        [[[[1.0, 2.0], [3.0, 4.0]]], [[[2.0, 9.0], [9.0, 9.0]]]]
    )
    band = torch.zeros_like(fp32, dtype=torch.bool)
    band[1, 0, 0, 0] = True
    cost, details = quant.displacement_cost(
        fp32,
        candidate,
        torch.zeros_like(fp32),
        band,
        torch.tensor([1e-6, 1e-6]),
        return_details=True,
    )
    expected = (candidate[0].square().mean().item() + 4.0) / 2.0
    assert cost.item() == pytest.approx(expected)
    assert details["fallback_count"] == 2
    assert details["empty_band_count"] == 1
    assert details["no_positive_slope_count"] == 1


def test_temporary_quantlinear_swap_restores_full_module_state_hash():
    model = _toy_model()
    block = model.image_encoder.blocks[0]
    original_ids = tuple(
        id(module)
        for module in (
            block.attn.qkv,
            block.attn.proj,
            block.mlp.lin1,
            block.mlp.lin2,
        )
    )
    before = quant._module_state_digest(model.image_encoder)
    _, _, metadata = quant.compute_block_displacement_costs(
        model,
        _toy_loader(),
        torch.device("cpu"),
        [3],
        mode="output_mse_probe",
        max_batches=1,
        num_blocks=1,
        activation_bit=3,
        return_metadata=True,
    )
    after = quant._module_state_digest(model.image_encoder)
    restored_ids = tuple(
        id(module)
        for module in (
            block.attn.qkv,
            block.attn.proj,
            block.mlp.lin1,
            block.mlp.lin2,
        )
    )
    assert before == after == metadata["model_hash_after"]
    assert original_ids == restored_ids
    assert metadata["model_hash_restored"] is True
    integrity = metadata["probe_integrity"]
    assert integrity["restore_checks"] == 2
    assert integrity["unique_probe_ids"] == 2
    assert integrity["all_probes_verified"] is True
    assert all(
        record["module_identity_restored"]
        and record["covered_by_final_model_hash"]
        for record in integrity["probes"]
    )


def test_weighted_boundary_probe_records_the_same_restoration_evidence():
    model = _toy_model()
    before = quant._module_state_digest(model.image_encoder)
    _, _, metadata = quant.compute_block_bl_output_probe_costs(
        model,
        _toy_loader(),
        torch.device("cpu"),
        [3],
        max_batches=1,
        num_blocks=1,
        activation_bit=3,
        return_metadata=True,
    )
    integrity = metadata["probe_integrity"]
    assert quant._module_state_digest(model.image_encoder) == before
    assert integrity["model_hash_before"] == before
    assert integrity["model_hash_after"] == before
    assert integrity["restore_checks"] == 2
    assert integrity["unique_probe_ids"] == 2
    assert integrity["all_probes_verified"] is True


def test_every_candidate_keeps_activation_bit_fixed_at_three():
    model = _toy_model()
    observed = []
    original = quant._make_quantlinear_like

    def recording_factory(linear, weight_bit, activation_bit=None, activation_threshold=None):
        observed.append((int(weight_bit), int(activation_bit)))
        return original(linear, weight_bit, activation_bit, activation_threshold)

    with patch.object(quant, "_make_quantlinear_like", side_effect=recording_factory):
        quant.compute_block_displacement_costs(
            model,
            _toy_loader(),
            torch.device("cpu"),
            [2, 4],
            mode="output_mse_probe",
            max_batches=1,
            num_blocks=1,
            activation_bit=3,
        )
    assert {weight for weight, _ in observed} == {2, 4}
    assert {activation for _, activation in observed} == {3}


def test_monotonic_envelope_is_nonincreasing_and_idempotent():
    raw = np.asarray([[5.0, 6.0, 3.0, 4.0], [9.0, 7.0, 8.0, 1.0]])
    fixed = quant.enforce_nonincreasing_costs(raw)
    assert np.all(fixed[..., :-1] >= fixed[..., 1:])
    np.testing.assert_array_equal(fixed, quant.enforce_nonincreasing_costs(fixed))


def test_toy_multiple_choice_dp_returns_verifiable_optimum():
    model = _toy_model()
    attn = np.asarray([[10.0, 5.0, 0.0]])
    mlp = np.asarray([[10.0, 5.0, 0.0]])
    attn_bits, mlp_bits, metadata = quant.dp_block_allocation(
        model,
        attn,
        mlp,
        [2, 3, 4],
        target_avg=3.0,
        num_blocks=1,
        return_metadata=True,
    )
    assert attn_bits.tolist() == [3]
    assert mlp_bits.tolist() == [3]
    assert metadata["selected_total_cost"] == pytest.approx(10.0)


def test_parameter_counts_come_from_modules_and_reconstruct_realized_average():
    model = _toy_model()
    counts = block_weight_parameter_counts(model.image_encoder, expected_blocks=1)
    assert counts == {
        "0": {"attn_weight_params": 6, "mlp_weight_params": 4}
    }
    avg = weight_only_average_bits(np.asarray([2]), np.asarray([4]), counts)
    assert avg == pytest.approx((6 * 2 + 4 * 4) / 10.0)


def test_deterministic_smoke_repeats_cache_raw_costs_and_bit_map():
    first_model = _toy_model()
    second_model = copy.deepcopy(first_model)

    def run(model):
        attn, mlp, metadata = quant.compute_block_displacement_costs(
            model,
            _toy_loader(),
            torch.device("cpu"),
            [2, 3, 4],
            mode="output_mse_probe",
            max_batches=1,
            num_blocks=1,
            activation_bit=3,
            return_metadata=True,
        )
        attn_envelope = quant.enforce_nonincreasing_costs(attn)
        mlp_envelope = quant.enforce_nonincreasing_costs(mlp)
        attn_bits, mlp_bits = quant.dp_block_allocation(
            model,
            attn_envelope,
            mlp_envelope,
            [2, 3, 4],
            target_avg=3.0,
            num_blocks=1,
        )
        return metadata["cache_digest"], attn, mlp, attn_bits, mlp_bits

    first = run(first_model)
    second = run(second_model)
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])
    np.testing.assert_array_equal(first[3], second[3])
    np.testing.assert_array_equal(first[4], second[4])
