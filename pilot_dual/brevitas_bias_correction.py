import hashlib
import hashlib
import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F

from pilot_dual.brevitas_activation_calibration import (
    encoder_linear_modules,
    quantlinear_weight_digest,
    verify_activation_thresholds_frozen,
)
from pilot_dual.feature_edge_anchored_clipping import (
    make_oof_folds,
    score_feature_edge_candidate,
)


DEFAULT_BIAS_ALPHAS = (0.0, 0.5, 1.0)
DEFAULT_GROUPED_BIAS_ANCHOR = (0.5, 0.5)


def resolve_global_bias_deployment(rows, deployment_alpha=None):
    oof_selected = min(
        rows,
        key=lambda row: (
            float(row["mean_feature_edge_discrepancy"]),
            float(row["alpha"]),
        ),
    )
    if deployment_alpha is None:
        return oof_selected, oof_selected, "oof_proxy"
    deployment_alpha = float(deployment_alpha)
    matches = [row for row in rows if float(row["alpha"]) == deployment_alpha]
    if len(matches) != 1:
        raise ValueError(f"Frozen deployment alpha {deployment_alpha} is not available")
    return oof_selected, matches[0], "frozen_cli"


def encoder_linear_group(name):
    if ".attn." in str(name):
        return "attn"
    if ".mlp." in str(name):
        return "mlp"
    raise ValueError(f"Cannot assign encoder Linear module to attn/mlp group: {name}")


def _tensor_digest(tensors):
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def snapshot_linear_biases(encoder, expected_modules=48):
    modules = encoder_linear_modules(encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} encoder Linear modules, found {len(modules)}"
        )
    missing = [name for name, module in modules.items() if module.bias is None]
    if missing:
        raise ValueError(f"Bias correction requires a bias for every module: {missing[:5]}")
    return {name: module.bias.detach().clone() for name, module in modules.items()}


def apply_bias_corrections(
    encoder,
    base_biases,
    corrections,
    alpha,
    expected_modules=48,
):
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError("Bias correction alpha must be finite and in [0, 1]")
    modules = encoder_linear_modules(encoder)
    expected_names = set(modules)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} encoder Linear modules, found {len(modules)}"
        )
    if set(base_biases) != expected_names or set(corrections) != expected_names:
        raise ValueError("Bias maps do not match the encoder module inventory")
    with torch.no_grad():
        for name, module in modules.items():
            base = base_biases[name].to(device=module.bias.device, dtype=module.bias.dtype)
            correction = corrections[name].to(
                device=module.bias.device, dtype=module.bias.dtype
            )
            if correction.shape != module.bias.shape:
                raise ValueError(f"Bias correction shape mismatch for {name}")
            module.bias.copy_(base + alpha * correction)
    deployed = {name: module.bias.detach().clone() for name, module in modules.items()}
    return {
        "alpha": alpha,
        "module_count": len(modules),
        "bias_sha256": _tensor_digest(deployed),
    }


def apply_grouped_bias_corrections(
    encoder,
    base_biases,
    corrections,
    alpha_attn,
    alpha_mlp,
    expected_modules=48,
):
    alphas = {"attn": float(alpha_attn), "mlp": float(alpha_mlp)}
    for group, alpha in alphas.items():
        if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
            raise ValueError(f"Bias correction {group} alpha must be finite and in [0, 1]")
    modules = encoder_linear_modules(encoder)
    expected_names = set(modules)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} encoder Linear modules, found {len(modules)}"
        )
    if set(base_biases) != expected_names or set(corrections) != expected_names:
        raise ValueError("Bias maps do not match the encoder module inventory")
    group_counts = {"attn": 0, "mlp": 0}
    with torch.no_grad():
        for name, module in modules.items():
            group = encoder_linear_group(name)
            group_counts[group] += 1
            base = base_biases[name].to(device=module.bias.device, dtype=module.bias.dtype)
            correction = corrections[name].to(
                device=module.bias.device, dtype=module.bias.dtype
            )
            if correction.shape != module.bias.shape:
                raise ValueError(f"Bias correction shape mismatch for {name}")
            module.bias.copy_(base + alphas[group] * correction)
    if not all(group_counts.values()):
        raise ValueError(f"Both attn and mlp groups must be non-empty: {group_counts}")
    deployed = {name: module.bias.detach().clone() for name, module in modules.items()}
    return {
        "alpha_attn": alphas["attn"],
        "alpha_mlp": alphas["mlp"],
        "module_count": len(modules),
        "group_counts": group_counts,
        "bias_sha256": _tensor_digest(deployed),
    }


def grouped_proxy_gate(candidate_results, anchor=DEFAULT_GROUPED_BIAS_ANCHOR):
    anchor = tuple(float(value) for value in anchor)
    by_pair = {
        (float(row["alpha_attn"]), float(row["alpha_mlp"])): row
        for row in candidate_results
    }
    if anchor not in by_pair:
        raise ValueError(f"Missing preregistered grouped-bias anchor {anchor}")
    if not by_pair:
        raise ValueError("Grouped-bias gate requires candidate results")
    fold_counts = {len(row["fold_scores"]) for row in by_pair.values()}
    if fold_counts != {4}:
        raise ValueError("Grouped-bias gate requires exactly four scores per candidate")
    selected_pair, selected = min(
        by_pair.items(),
        key=lambda item: (
            float(item[1]["mean_feature_edge_discrepancy"]),
            item[0][0],
            item[0][1],
        ),
    )
    anchor_row = by_pair[anchor]
    anchor_score = float(anchor_row["mean_feature_edge_discrepancy"])
    selected_score = float(selected["mean_feature_edge_discrepancy"])
    if not np.isfinite(anchor_score) or anchor_score <= 0.0:
        raise ValueError("Grouped-bias anchor score must be finite and positive")
    relative_improvement = (anchor_score - selected_score) / anchor_score
    improving_folds = sum(
        float(candidate) < float(baseline)
        for candidate, baseline in zip(
            selected["fold_scores"], anchor_row["fold_scores"]
        )
    )
    passed = relative_improvement >= 0.005 and improving_folds >= 3
    return {
        "anchor": {"alpha_attn": anchor[0], "alpha_mlp": anchor[1]},
        "selected": {
            "alpha_attn": selected_pair[0],
            "alpha_mlp": selected_pair[1],
        },
        "anchor_mean_feature_edge_discrepancy": anchor_score,
        "selected_mean_feature_edge_discrepancy": selected_score,
        "relative_proxy_improvement": float(relative_improvement),
        "minimum_relative_proxy_improvement": 0.005,
        "improving_folds": int(improving_folds),
        "minimum_improving_folds": 3,
        "passed": bool(passed),
        "decision": "evaluate_heldout_once" if passed else "freeze_global_alpha_0.5",
    }


@torch.inference_mode()
def estimate_local_mean_bias_corrections(
    encoder,
    images,
    sample_indices,
    device,
    expected_modules=48,
):
    """Estimate E[float-linear(x) - quant-linear(x)] for each output channel."""
    modules = encoder_linear_modules(encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} encoder Linear modules, found {len(modules)}"
        )
    indices = [int(index) for index in sample_indices]
    if not indices:
        raise ValueError("Bias correction requires at least one calibration image")
    if min(indices) < 0 or max(indices) >= len(images):
        raise IndexError("Bias correction sample index is out of range")

    sums = {
        name: torch.zeros(module.out_features, dtype=torch.float64)
        for name, module in modules.items()
    }
    counts = {name: 0 for name in modules}
    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
                raise ValueError(f"Bias correction hook received non-tensor data for {name}")
            local_fp = F.linear(inputs[0], module.weight, module.bias)
            error = local_fp - output
            if error.shape[-1] != module.out_features:
                raise RuntimeError(f"Unexpected output shape for {name}: {tuple(error.shape)}")
            reduce_dims = tuple(range(error.ndim - 1))
            channel_sum = error.double().sum(dim=reduce_dims).detach().cpu()
            positions = int(error.numel() // error.shape[-1])
            sums[name].add_(channel_sum)
            counts[name] += positions
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_hook(make_hook(name)))
    encoder.eval()
    try:
        for index in indices:
            image = images[index].to(device=device, dtype=torch.float32)
            encoder(image)
            del image
    finally:
        for handle in handles:
            handle.remove()

    corrections = {}
    for name in modules:
        if counts[name] <= 0:
            raise RuntimeError(f"Bias correction hook did not observe {name}")
        correction = sums[name] / float(counts[name])
        if not torch.isfinite(correction).all():
            raise RuntimeError(f"Non-finite bias correction for {name}")
        corrections[name] = correction.float()
    return corrections, {
        "samples": len(indices),
        "forward_passes": len(indices),
        "module_count": len(modules),
        "position_counts": counts,
    }


@torch.inference_mode()
def run_feature_edge_bias_correction_oof(
    encoder,
    cache,
    records,
    activation_thresholds,
    device,
    alphas=DEFAULT_BIAS_ALPHAS,
    deployment_alpha=None,
    expected_modules=48,
    expected_domain_counts=(11, 11, 10),
):
    """Select a global bias-correction multiplier with four-fold image-only OOF."""
    alphas = tuple(float(alpha) for alpha in alphas)
    if alphas != DEFAULT_BIAS_ALPHAS:
        raise ValueError(f"This preregistered pilot requires alphas={DEFAULT_BIAS_ALPHAS}")
    if len(records) != 32 or len(cache.get("images", [])) != 32:
        raise ValueError("Bias correction OOF requires exactly 32 calibration images")
    expected_domain_counts = [int(value) for value in expected_domain_counts]
    domain_counts = [
        sum(int(record["domain_index"]) == domain for record in records)
        for domain in range(len(expected_domain_counts))
    ]
    if domain_counts != expected_domain_counts:
        raise ValueError(
            f"Bias correction domain counts mismatch: {domain_counts} != "
            f"{expected_domain_counts}"
        )

    folds = make_oof_folds(records, num_folds=4)
    if [len(fold) for fold in folds] != [8, 8, 8, 8]:
        raise RuntimeError("Bias correction OOF requires four eight-image folds")
    base_biases = snapshot_linear_biases(encoder, expected_modules=expected_modules)
    base_bias_digest = _tensor_digest(base_biases)
    weight_digest_before = quantlinear_weight_digest(encoder)
    candidate_scores = {alpha: [] for alpha in alphas}
    fold_rows = []
    correction_forwards = 0
    scoring_forwards = 0
    started = time.perf_counter()
    all_indices = set(range(32))

    for fold_index, validation_indices in enumerate(folds):
        training_indices = sorted(all_indices - set(validation_indices))
        apply_bias_corrections(
            encoder,
            base_biases,
            {name: torch.zeros_like(value) for name, value in base_biases.items()},
            alpha=0.0,
            expected_modules=expected_modules,
        )
        corrections, estimation = estimate_local_mean_bias_corrections(
            encoder,
            cache["images"],
            training_indices,
            device,
            expected_modules=expected_modules,
        )
        correction_forwards += int(estimation["forward_passes"])
        candidates = []
        for alpha in alphas:
            apply_bias_corrections(
                encoder,
                base_biases,
                corrections,
                alpha,
                expected_modules=expected_modules,
            )
            score, per_image = score_feature_edge_candidate(
                encoder, cache, validation_indices, device
            )
            scoring_forwards += len(validation_indices)
            candidate_scores[alpha].append(score)
            candidates.append({
                "alpha": alpha,
                "feature_edge_discrepancy": float(score),
                "per_image_discrepancy": per_image,
            })
        fold_rows.append({
            "fold": fold_index,
            "statistics_indices": training_indices,
            "selection_indices": list(validation_indices),
            "candidates": candidates,
        })

    rows = [{
        "alpha": alpha,
        "fold_scores": [float(value) for value in candidate_scores[alpha]],
        "mean_feature_edge_discrepancy": float(np.mean(candidate_scores[alpha])),
    } for alpha in alphas]
    oof_selected, selected, deployment_alpha_source = (
        resolve_global_bias_deployment(rows, deployment_alpha)
    )

    apply_bias_corrections(
        encoder,
        base_biases,
        {name: torch.zeros_like(value) for name, value in base_biases.items()},
        alpha=0.0,
        expected_modules=expected_modules,
    )
    full_corrections, full_estimation = estimate_local_mean_bias_corrections(
        encoder,
        cache["images"],
        range(32),
        device,
        expected_modules=expected_modules,
    )
    correction_forwards += int(full_estimation["forward_passes"])
    deployment = apply_bias_corrections(
        encoder,
        base_biases,
        full_corrections,
        selected["alpha"],
        expected_modules=expected_modules,
    )
    threshold_verification = verify_activation_thresholds_frozen(
        encoder, activation_thresholds, expected_modules=expected_modules
    )
    weight_digest_after = quantlinear_weight_digest(encoder)
    if weight_digest_after != weight_digest_before:
        raise RuntimeError("QuantLinear weights changed during bias correction")

    norms = np.asarray(
        [float(value.double().norm().item()) for value in full_corrections.values()],
        dtype=np.float64,
    )
    expected_correction_forwards = 4 * 24 + 32
    expected_scoring_forwards = 4 * len(alphas) * 8
    if correction_forwards != expected_correction_forwards:
        raise RuntimeError(
            f"Expected {expected_correction_forwards} correction forwards, "
            f"got {correction_forwards}"
        )
    if scoring_forwards != expected_scoring_forwards:
        raise RuntimeError(
            f"Expected {expected_scoring_forwards} scoring forwards, got {scoring_forwards}"
        )
    return {
        "method": "image_only_local_mean_bias_correction_oof",
        "label_free": True,
        "gt_mask_accessed": False,
        "bbox_accessed": False,
        "uses_prompt_encoder": False,
        "uses_mask_decoder": False,
        "uses_heldout_data_for_selection": False,
        "alphas": list(alphas),
        "folds": fold_rows,
        "candidate_results": rows,
        "selected": dict(selected),
        "oof_selected": dict(oof_selected),
        "deployment_alpha_source": deployment_alpha_source,
        "oof_selected_matches_deployment": bool(
            float(oof_selected["alpha"]) == float(selected["alpha"])
        ),
        "full_data_correction_norm_summary": {
            "count": int(norms.size),
            "min": float(norms.min()),
            "median": float(np.median(norms)),
            "mean": float(norms.mean()),
            "max": float(norms.max()),
        },
        "correction_estimation_forward_passes": correction_forwards,
        "candidate_scoring_forward_passes": scoring_forwards,
        "backward_passes": 0,
        "base_bias_sha256": base_bias_digest,
        "deployed_bias_sha256": deployment["bias_sha256"],
        "weight_sha256_before": weight_digest_before,
        "weight_sha256_after": weight_digest_after,
        "weight_unchanged": True,
        "activation_threshold_verification": threshold_verification,
        "deployment": deployment,
        "elapsed_seconds": float(time.perf_counter() - started),
        "data_budget_images": 32,
        "domain_counts": domain_counts,
        "batch_fields_accessed": ["image", "case_id", "source_index"],
    }


@torch.inference_mode()
def run_grouped_feature_edge_bias_correction_oof(
    encoder,
    cache,
    records,
    activation_thresholds,
    device,
    alphas=DEFAULT_BIAS_ALPHAS,
    expected_modules=48,
    expected_domain_counts=(11, 11, 10),
):
    """Select separate attention/MLP bias multipliers with four-fold OOF."""
    alphas = tuple(float(alpha) for alpha in alphas)
    if alphas != DEFAULT_BIAS_ALPHAS:
        raise ValueError(f"This preregistered pilot requires alphas={DEFAULT_BIAS_ALPHAS}")
    if len(records) != 32 or len(cache.get("images", [])) != 32:
        raise ValueError("Grouped bias correction OOF requires exactly 32 images")
    expected_domain_counts = [int(value) for value in expected_domain_counts]
    domain_counts = [
        sum(int(record["domain_index"]) == domain for record in records)
        for domain in range(len(expected_domain_counts))
    ]
    if domain_counts != expected_domain_counts:
        raise ValueError(
            f"Grouped bias domain counts mismatch: {domain_counts} != "
            f"{expected_domain_counts}"
        )

    folds = make_oof_folds(records, num_folds=4)
    if [len(fold) for fold in folds] != [8, 8, 8, 8]:
        raise RuntimeError("Grouped bias correction OOF requires four eight-image folds")
    pairs = tuple(itertools.product(alphas, repeat=2))
    base_biases = snapshot_linear_biases(encoder, expected_modules=expected_modules)
    base_bias_digest = _tensor_digest(base_biases)
    zero_corrections = {name: torch.zeros_like(value) for name, value in base_biases.items()}
    weight_digest_before = quantlinear_weight_digest(encoder)
    candidate_scores = {pair: [] for pair in pairs}
    fold_rows = []
    correction_forwards = 0
    scoring_forwards = 0
    started = time.perf_counter()
    all_indices = set(range(32))

    for fold_index, validation_indices in enumerate(folds):
        training_indices = sorted(all_indices - set(validation_indices))
        apply_grouped_bias_corrections(
            encoder, base_biases, zero_corrections, 0.0, 0.0,
            expected_modules=expected_modules,
        )
        corrections, estimation = estimate_local_mean_bias_corrections(
            encoder,
            cache["images"],
            training_indices,
            device,
            expected_modules=expected_modules,
        )
        correction_forwards += int(estimation["forward_passes"])
        candidates = []
        for alpha_attn, alpha_mlp in pairs:
            apply_grouped_bias_corrections(
                encoder,
                base_biases,
                corrections,
                alpha_attn,
                alpha_mlp,
                expected_modules=expected_modules,
            )
            score, per_image = score_feature_edge_candidate(
                encoder, cache, validation_indices, device
            )
            scoring_forwards += len(validation_indices)
            candidate_scores[(alpha_attn, alpha_mlp)].append(score)
            candidates.append({
                "alpha_attn": alpha_attn,
                "alpha_mlp": alpha_mlp,
                "feature_edge_discrepancy": float(score),
                "per_image_discrepancy": per_image,
            })
        fold_rows.append({
            "fold": fold_index,
            "statistics_indices": training_indices,
            "selection_indices": list(validation_indices),
            "candidates": candidates,
        })

    rows = [{
        "alpha_attn": pair[0],
        "alpha_mlp": pair[1],
        "fold_scores": [float(value) for value in candidate_scores[pair]],
        "mean_feature_edge_discrepancy": float(np.mean(candidate_scores[pair])),
    } for pair in pairs]
    gate = grouped_proxy_gate(rows)
    selected_pair = (
        float(gate["selected"]["alpha_attn"]),
        float(gate["selected"]["alpha_mlp"]),
    )
    selected = next(
        row for row in rows
        if (row["alpha_attn"], row["alpha_mlp"]) == selected_pair
    )

    apply_grouped_bias_corrections(
        encoder, base_biases, zero_corrections, 0.0, 0.0,
        expected_modules=expected_modules,
    )
    full_corrections, full_estimation = estimate_local_mean_bias_corrections(
        encoder,
        cache["images"],
        range(32),
        device,
        expected_modules=expected_modules,
    )
    correction_forwards += int(full_estimation["forward_passes"])
    deployment = apply_grouped_bias_corrections(
        encoder,
        base_biases,
        full_corrections,
        selected_pair[0],
        selected_pair[1],
        expected_modules=expected_modules,
    )
    threshold_verification = verify_activation_thresholds_frozen(
        encoder, activation_thresholds, expected_modules=expected_modules
    )
    weight_digest_after = quantlinear_weight_digest(encoder)
    if weight_digest_after != weight_digest_before:
        raise RuntimeError("QuantLinear weights changed during grouped bias correction")

    norms = np.asarray(
        [float(value.double().norm().item()) for value in full_corrections.values()],
        dtype=np.float64,
    )
    expected_correction_forwards = 4 * 24 + 32
    expected_scoring_forwards = 4 * len(pairs) * 8
    if correction_forwards != expected_correction_forwards:
        raise RuntimeError(
            f"Expected {expected_correction_forwards} correction forwards, "
            f"got {correction_forwards}"
        )
    if scoring_forwards != expected_scoring_forwards:
        raise RuntimeError(
            f"Expected {expected_scoring_forwards} scoring forwards, got {scoring_forwards}"
        )
    return {
        "method": "image_only_grouped_local_mean_bias_correction_oof",
        "label_free": True,
        "gt_mask_accessed": False,
        "bbox_accessed": False,
        "uses_prompt_encoder": False,
        "uses_mask_decoder": False,
        "uses_heldout_data_for_selection": False,
        "alphas": list(alphas),
        "candidate_pairs": len(pairs),
        "folds": fold_rows,
        "candidate_results": rows,
        "selected": dict(selected),
        "proxy_gate": gate,
        "full_data_correction_norm_summary": {
            "count": int(norms.size),
            "min": float(norms.min()),
            "median": float(np.median(norms)),
            "mean": float(norms.mean()),
            "max": float(norms.max()),
        },
        "correction_estimation_forward_passes": correction_forwards,
        "candidate_scoring_forward_passes": scoring_forwards,
        "backward_passes": 0,
        "base_bias_sha256": base_bias_digest,
        "deployed_bias_sha256": deployment["bias_sha256"],
        "weight_sha256_before": weight_digest_before,
        "weight_sha256_after": weight_digest_after,
        "weight_unchanged": True,
        "activation_threshold_verification": threshold_verification,
        "deployment": deployment,
        "elapsed_seconds": float(time.perf_counter() - started),
        "data_budget_images": 32,
        "domain_counts": domain_counts,
        "batch_fields_accessed": ["image", "case_id", "source_index"],
    }
