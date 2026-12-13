#!/usr/bin/env python3
"""Post-training mixed-precision quantization for the MedSAM image encoder.

The matched ContourMPQ protocol uses executable group-bit probes with fixed A3
and dynamic programming for the exact parameter-weighted bit budget.

The paper's Algorithm 1 uses boundary_only_probe, block groups and the DP
solver. See docs/algorithm.md for the entry points and comparison modes.
The historical names "fisher_mode", "head_bits" and "neuron_bits" also
serve other experiments. In this path each block contributes two groups.
"""

import os, sys, json, argparse, random, hashlib, time, re, copy
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, ConcatDataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from contourmpq.provenance import source_state
from segment_anything import sam_model_registry
from pilot_phase1.dataset import PolypDataset
from pilot_dual.evaluation_acceleration import compute_all_metrics_fast as compute_all_metrics
from pilot_dual.core_qa import (
    block_weight_parameter_counts,
    controlled_weight_parameters,
    core_qa_method_digest,
    validate_controlled_fisher,
    weight_only_average_bits,
)
from pilot_dual.bdmpq_manifests import verify_paper_draw

METRIC_KEYS = [
    "dice",
    "iou",
    "boundary_f1",
    "hd95",
    "surface_hd95",
    "assd",
    "nsd_3",
    "boundary_iou_3",
]
_EVALUATION_CALLS = 0

_DISPLACEMENT_IMPORTANCE_OBJECTIVES = {
    "bl_displacement_probe": "fp32_pseudo_boundary_mean_squared_normal_displacement",
    "boundary_only_probe": "fp32_pseudo_boundary_logit_mse",
    "output_mse_probe": "fp32_global_logit_mse",
}


def displacement_importance_objective(mode):
    try:
        return _DISPLACEMENT_IMPORTANCE_OBJECTIVES[mode]
    except KeyError as exc:
        raise ValueError(f"Unsupported displacement probe mode: {mode}") from exc


def cached_displacement_metadata(cached_result, mode):
    if cached_result.get("fisher_mode") != mode:
        raise ValueError(
            "Allocation cache fisher mode mismatch: "
            f"{cached_result.get('fisher_mode')} vs {mode}"
        )
    metadata = cached_result.get("boundary_displacement")
    if not isinstance(metadata, dict):
        raise ValueError(
            "Displacement-mode allocation cache is missing boundary_displacement metadata"
        )
    expected_objective = displacement_importance_objective(mode)
    if metadata.get("importance_objective") != expected_objective:
        raise ValueError(
            "Allocation cache importance objective mismatch: "
            f"{metadata.get('importance_objective')} vs {expected_objective}"
        )
    return copy.deepcopy(metadata)
from pilot_dual.recovery import recovery_finetune
from pilot_dual.quant_protocol import (
    adapted_result_label,
    add_quant_protocol_args,
    protocol_result_fields,
    resolve_quant_protocol,
    get_evaluation_runtime,
    validate_formal_ptq_protocol,
)
from pilot_dual.brevitas_activation_calibration import (
    apply_activation_thresholds,
    collect_activation_thresholds,
    encoder_linear_modules,
    set_quantlinear_activation_threshold,
    verify_activation_thresholds_frozen,
)
from quantization import (
    allocate_bitwidth_from_sensitivity, compute_quant_stats,
    fake_quantize_per_channel, fake_quantize_per_tensor,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _git_state():
    return source_state()


def _merge_source_metadata_preserving_run_commit(results, source_metadata):
    """Namespace source provenance without replacing the producing commit."""
    run_commit = results.get("commit_sha")
    metadata = dict(source_metadata)
    metadata["source_commit_sha"] = metadata.pop("commit_sha", None)
    results.update(metadata)
    if run_commit is not None:
        results["commit_sha"] = run_commit


def _select_calibration_indices(
    train_indices, n_calibration, calibration_seed=None, dataset_index=0
):
    """Select a reproducible calibration subset without changing the data split."""
    train_indices = list(train_indices)
    n_selected = min(max(int(n_calibration), 0), len(train_indices))
    if calibration_seed is None:
        return train_indices[:n_selected]

    generator = torch.Generator().manual_seed(
        int(calibration_seed) + 1009 * int(dataset_index)
    )
    order = torch.randperm(len(train_indices), generator=generator).tolist()
    return [train_indices[idx] for idx in order[:n_selected]]


def _balanced_batch_counts(n_datasets, total_batches):
    """Allocate a total probe budget across datasets in round-robin order."""
    n_datasets = int(n_datasets)
    total_batches = int(total_batches)
    if n_datasets <= 0:
        raise ValueError("n_datasets must be positive")
    if total_batches < 0:
        raise ValueError("total_batches cannot be negative")
    base, remainder = divmod(total_batches, n_datasets)
    return [base + int(idx < remainder) for idx in range(n_datasets)]


def _round_robin_concat_indices(dataset_lengths):
    """Return global ConcatDataset indices interleaved across datasets."""
    lengths = [int(length) for length in dataset_lengths]
    if any(length < 0 for length in lengths):
        raise ValueError("dataset lengths cannot be negative")

    offsets = []
    offset = 0
    for length in lengths:
        offsets.append(offset)
        offset += length

    indices = []
    for local_index in range(max(lengths, default=0)):
        for dataset_index, length in enumerate(lengths):
            if local_index < length:
                indices.append(offsets[dataset_index] + local_index)
    return indices


def _pseudo_boundary_fisher_weights(
    logits, boundary_weight=4.0, mask_weight=0.25, threshold=0.5
):
    """Build label-free curvature and pseudo-boundary weights from FP32 logits."""
    with torch.no_grad():
        probability = torch.sigmoid(logits.detach())
        pseudo_mask = (probability > float(threshold)).float()
        pseudo_boundary = _bnd(pseudo_mask)
        curvature = probability * (1.0 - probability)
        return curvature * (
            1.0
            + float(mask_weight) * pseudo_mask
            + float(boundary_weight) * pseudo_boundary
        )


def compute_fisher(
    model,
    dataloader,
    device,
    bw=3.0,
    mode="bl",
    max_batches=None,
    boundary_weight=4.0,
    mask_weight=0.25,
    threshold=0.5,
    normalized_bl_base_weight=1.0,
    normalized_bl_boundary_weight=1.0,
    normalized_bl_dice_weight=1.0,
    normalized_bl_boundary_source="leverage",
    trainable_parameter_names=None,
):
    """Boundary-Leverage Fisher surrogate.

    ``bl`` keeps the historical weighted-loss empirical Fisher.
    ``bl_logit_probe`` uses GT-mask boundaries with a Rademacher logit probe.
    ``bl_pseudo_logit_probe`` replaces GT boundaries with FP32 pseudo-boundaries
    and curvature weights, matching the label-free output-probe main path.
    """
    supported_modes = {
        "bl",
        "bl_normalized",
        "bl_logit_probe",
        "bl_pseudo_logit_probe",
        "standard",
    }
    if mode not in supported_modes:
        raise ValueError(f"Unsupported fisher mode for compute_fisher: {mode}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    named_encoder_parameters = dict(model.image_encoder.named_parameters())
    if trainable_parameter_names is None:
        selected_parameter_names = set(named_encoder_parameters)
    else:
        selected_parameter_names = set(trainable_parameter_names)
        missing = sorted(selected_parameter_names - set(named_encoder_parameters))
        if missing:
            raise ValueError(
                f"Unknown Fisher trainable parameters: {missing[:5]}"
            )
    for name, parameter in named_encoder_parameters.items():
        parameter.requires_grad_(name in selected_parameter_names)
    fisher = {
        name: torch.zeros_like(parameter, device="cpu")
        for name, parameter in named_encoder_parameters.items()
        if name in selected_parameter_names
    }
    k3 = torch.ones(1, 1, 3, 3, device=device)
    eps = 1e-6
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    original_forward = model.image_encoder.forward

    def checkpointed_forward(x):
        x = model.image_encoder.patch_embed(x)
        if model.image_encoder.pos_embed is not None:
            x = x + model.image_encoder.pos_embed
        for block in model.image_encoder.blocks:
            x = ckpt_fn(block, x, use_reentrant=False)
        return model.image_encoder.neck(x.permute(0, 3, 1, 2))

    model.image_encoder.forward = checkpointed_forward
    n_samples = 0
    description = {
        "bl": "BL-Fisher",
        "bl_normalized": "BL-Normalized-Fisher",
        "bl_logit_probe": "BL-LogitProbe-Fisher",
        "bl_pseudo_logit_probe": "BL-PseudoLogitProbe-Fisher",
        "standard": "Standard-Fisher",
    }[mode]

    for batch_index, batch in enumerate(
        tqdm(dataloader, desc=description, leave=False)
    ):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        images = batch["image"].to(device)
        masks = None
        if mode != "bl_pseudo_logit_probe":
            masks = batch["mask_256"].to(device).float()
        boxes = batch["bbox"].to(device).float()
        if boxes.dim() == 2:
            boxes = boxes[:, None, :]
        batch_size = images.shape[0]

        if mode in {"bl", "bl_normalized", "bl_logit_probe"}:
            with torch.no_grad():
                dilated = F.conv2d(masks, k3, padding=1).clamp(0, 1)
                eroded = 1.0 - F.conv2d(1.0 - masks, k3, padding=1).clamp(0, 1)
                boundary_band = (dilated - eroded).clamp(0, 1)

        model.zero_grad()
        embeddings = model.image_encoder(images)
        with torch.no_grad():
            sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
        logits, _ = model.mask_decoder(
            image_embeddings=embeddings,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )

        if mode in {"bl", "bl_normalized", "bl_logit_probe"}:
            with torch.no_grad():
                grad_y = F.pad(
                    logits[:, :, 1:, :] - logits[:, :, :-1, :],
                    (0, 0, 0, 1),
                )
                grad_x = F.pad(
                    logits[:, :, :, 1:] - logits[:, :, :, :-1],
                    (0, 1, 0, 0),
                )
                logit_slope = torch.sqrt(grad_x ** 2 + grad_y ** 2 + eps)
                fisher_weight = boundary_band / (logit_slope + eps) ** 2
                normalizer = boundary_band.sum(
                    dim=(1, 2, 3), keepdim=True
                ) + eps
                fisher_weight = fisher_weight / normalizer
        elif mode == "bl_pseudo_logit_probe":
            fisher_weight = _pseudo_boundary_fisher_weights(
                logits,
                boundary_weight=boundary_weight,
                mask_weight=mask_weight,
                threshold=threshold,
            )
            fisher_weight = fisher_weight / fisher_weight.sum(
                dim=(1, 2, 3), keepdim=True
            ).clamp_min(eps)

        if mode in {"bl_logit_probe", "bl_pseudo_logit_probe"}:
            probe = torch.empty_like(logits).bernoulli_(0.5).mul_(2.0).sub_(1.0)
            loss = (
                probe * torch.sqrt(fisher_weight.clamp_min(0.0)) * logits
            ).reshape(batch_size, -1).sum(dim=1).sum()
        elif mode == "bl_normalized":
            if normalized_bl_boundary_source == "band":
                normalized_boundary_weights = boundary_band
            elif normalized_bl_boundary_source == "leverage":
                normalized_boundary_weights = fisher_weight
            else:
                raise ValueError(
                    "normalized_bl_boundary_source must be 'band' or 'leverage'"
                )
            loss = normalized_boundary_segmentation_loss(
                logits,
                masks,
                normalized_boundary_weights,
                base_weight=normalized_bl_base_weight,
                boundary_weight=normalized_bl_boundary_weight,
                dice_weight=normalized_bl_dice_weight,
            )
        else:
            weight_map = 1.0 + fisher_weight * bw if mode == "bl" else 1.0
            bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
            loss = (weight_map * bce).sum()
            prediction = torch.sigmoid(logits).reshape(batch_size, -1).float()
            target = masks.reshape(batch_size, -1).float()
            intersection = (prediction * target).sum(dim=1)
            dice = 1.0 - (2.0 * intersection + 1e-5) / (
                prediction.pow(2).sum(dim=1)
                + target.pow(2).sum(dim=1)
                + 1e-5
            )
            loss = loss + dice.sum()

        loss.backward()
        has_nan = any(
            parameter.grad is not None and parameter.grad.isnan().any().item()
            for _, parameter in model.image_encoder.named_parameters()
        )
        if has_nan:
            model.zero_grad()
            continue
        with torch.no_grad():
            for name, parameter in model.image_encoder.named_parameters():
                if parameter.grad is not None:
                    fisher[name] += parameter.grad.detach().float().cpu() ** 2
        model.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        n_samples += batch_size

    model.image_encoder.forward = original_forward
    for name in fisher:
        fisher[name] /= max(n_samples, 1)
    for parameter in model.image_encoder.parameters():
        parameter.requires_grad_(False)
    return fisher


def normalized_boundary_segmentation_loss(
    logits,
    masks,
    boundary_weights,
    base_weight=1.0,
    boundary_weight=1.0,
    dice_weight=1.0,
    eps=1e-6,
):
    """Per-sample normalized BCE + boundary BCE + soft Dice objective."""
    batch_size = logits.shape[0]
    bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
    base_bce = bce.reshape(batch_size, -1).mean(dim=1)

    nonnegative_weights = boundary_weights.clamp_min(0.0)
    flat_weights = nonnegative_weights.reshape(batch_size, -1)
    boundary_bce = (
        (bce * nonnegative_weights).reshape(batch_size, -1).sum(dim=1)
        / flat_weights.sum(dim=1).clamp_min(eps)
    )

    prediction = torch.sigmoid(logits).reshape(batch_size, -1).float()
    target = masks.reshape(batch_size, -1).float()
    intersection = (prediction * target).sum(dim=1)
    dice = 1.0 - (2.0 * intersection + 1e-5) / (
        prediction.pow(2).sum(dim=1)
        + target.pow(2).sum(dim=1)
        + 1e-5
    )
    per_sample = (
        float(base_weight) * base_bce
        + float(boundary_weight) * boundary_bce
        + float(dice_weight) * dice
    )
    return per_sample.sum()


def normalize_fisher_trace(fisher, eps=1e-24):
    """Normalize a diagonal sensitivity tensor collection to unit trace."""
    trace = sum(value.double().sum().item() for value in fisher.values())
    denominator = max(float(trace), float(eps))
    return {name: value / denominator for name, value in fisher.items()}, trace


def combine_normalized_fisher_components(components, weights):
    """Mix independently estimated Fisher components without gradient cross terms."""
    if not components:
        raise ValueError("At least one non-zero Fisher component is required")
    normalized = {}
    traces = {}
    for component_name, fisher in components.items():
        normalized[component_name], traces[component_name] = normalize_fisher_trace(fisher)
    first = next(iter(normalized.values()))
    combined = {name: torch.zeros_like(value) for name, value in first.items()}
    for component_name, fisher in normalized.items():
        coefficient = float(weights.get(component_name, 0.0))
        for name, value in fisher.items():
            combined[name] += coefficient * value
    return combined, traces

def sum_fisher(fl, pi=None):
    R = len(fl)
    if pi is None: pi = np.full(R, 1.0 / R)
    pi = np.asarray(pi, dtype=np.float64) / np.sum(pi)
    c = {}
    for n in fl[0]:
        a = torch.zeros_like(fl[0][n])
        for r, f in enumerate(fl): a = a + float(pi[r]) * f[n]
        c[n] = a
    return c


def compute_scores(model, fisher, bit_options, num_blocks=12, num_heads=12):
    """Multi-bitwidth quantization-aware scoring: D_g = Σ_b w(b) * 0.5 * F * err(b)²"""
    mlp_dim = model.image_encoder.blocks[0].mlp.lin1.weight.shape[0]
    weights = {b: 1.0 / b for b in bit_options}
    tw = sum(weights.values())
    weights = {b: w / tw for b, w in weights.items()}

    head_scores = np.zeros(num_blocks * num_heads, dtype=np.float32)
    mlp_scores = np.zeros(num_blocks * mlp_dim, dtype=np.float32)

    for l in range(num_blocks):
        attn = model.image_encoder.blocks[l].attn
        dim = attn.qkv.weight.shape[1]
        head_dim = dim // num_heads

        theta_qkv = attn.qkv.weight.data.float().cpu().numpy()
        theta_proj = attn.proj.weight.data.float().cpu().numpy()
        has_bias = attn.qkv.bias is not None
        if has_bias: theta_qkv_b = attn.qkv.bias.data.float().cpu().numpy()

        F_qkv = fisher.get(f"blocks.{l}.attn.qkv.weight", torch.zeros(attn.qkv.weight.shape)).numpy()
        F_proj = fisher.get(f"blocks.{l}.attn.proj.weight", torch.zeros(attn.proj.weight.shape)).numpy()
        if has_bias:
            F_qkv_b = fisher.get(f"blocks.{l}.attn.qkv.bias", torch.zeros(attn.qkv.bias.shape)).numpy()

        for bw in bit_options:
            qkv_q = fake_quantize_per_channel(theta_qkv, bw)
            proj_q = fake_quantize_per_channel(theta_proj, bw)
            qkv_err = theta_qkv - qkv_q
            proj_err = theta_proj - proj_q
            if has_bias:
                qkv_b_q = fake_quantize_per_tensor(theta_qkv_b, bw)
                qkv_b_err = theta_qkv_b - qkv_b_q

            for h in range(num_heads):
                q = slice(h * head_dim, (h + 1) * head_dim)
                k = slice(dim + h * head_dim, dim + (h + 1) * head_dim)
                v = slice(2 * dim + h * head_dim, 2 * dim + (h + 1) * head_dim)
                p = slice(h * head_dim, (h + 1) * head_dim)

                err_parts = [qkv_err[q].reshape(-1), qkv_err[k].reshape(-1),
                             qkv_err[v].reshape(-1), proj_err[:, p].reshape(-1)]
                F_parts = [F_qkv[q].reshape(-1), F_qkv[k].reshape(-1),
                           F_qkv[v].reshape(-1), F_proj[:, p].reshape(-1)]
                if has_bias:
                    err_parts += [qkv_b_err[q], qkv_b_err[k], qkv_b_err[v]]
                    F_parts += [F_qkv_b[q], F_qkv_b[k], F_qkv_b[v]]

                err_g = np.concatenate(err_parts)
                F_g = np.concatenate(F_parts)
                head_scores[l * num_heads + h] += weights[bw] * float(0.5 * (F_g * err_g ** 2).sum())

        mlp = model.image_encoder.blocks[l].mlp
        theta_l1w = mlp.lin1.weight.data.float().cpu().numpy()
        theta_l2w = mlp.lin2.weight.data.float().cpu().numpy()
        has_mlp_bias = mlp.lin1.bias is not None
        if has_mlp_bias: theta_l1b = mlp.lin1.bias.data.float().cpu().numpy()

        F_l1w = fisher.get(f"blocks.{l}.mlp.lin1.weight", torch.zeros(mlp.lin1.weight.shape)).numpy()
        F_l2w = fisher.get(f"blocks.{l}.mlp.lin2.weight", torch.zeros(mlp.lin2.weight.shape)).numpy()
        if has_mlp_bias: F_l1b = fisher.get(f"blocks.{l}.mlp.lin1.bias", torch.zeros(mlp_dim)).numpy()

        for bw in bit_options:
            l1w_q = fake_quantize_per_channel(theta_l1w, bw)
            l2w_q = fake_quantize_per_channel(theta_l2w, bw)
            l1_err = theta_l1w - l1w_q
            l2_err = theta_l2w - l2w_q

            err_g = np.concatenate([l1_err, l2_err.T], axis=1)
            F_g = np.concatenate([F_l1w, F_l2w.T], axis=1)
            if has_mlp_bias:
                l1b_q = fake_quantize_per_tensor(theta_l1b, bw)
                l1b_err = theta_l1b - l1b_q
                err_g = np.concatenate([err_g, l1b_err[:, None]], axis=1)
                F_g = np.concatenate([F_g, F_l1b[:, None].astype(np.float32)], axis=1)

            sl = slice(l * mlp_dim, (l + 1) * mlp_dim)
            mlp_scores[sl] += weights[bw] * (0.5 * (F_g * err_g ** 2).sum(axis=1))

    return head_scores, mlp_scores


def compute_cost_tables(model, fisher, bit_options, num_blocks=12, num_heads=12):
    """Per-group, per-bit quantization distortion D_g(b). fisher=None gives quant-error-only."""
    bit_options = sorted(bit_options)
    mlp_dim = model.image_encoder.blocks[0].mlp.lin1.weight.shape[0]
    head_costs = np.zeros((num_blocks * num_heads, len(bit_options)), dtype=np.float64)
    mlp_costs = np.zeros((num_blocks * mlp_dim, len(bit_options)), dtype=np.float64)

    def f_or_ones(name, shape):
        if fisher is None:
            return np.ones(tuple(shape), dtype=np.float32)
        return fisher.get(name, torch.zeros(shape)).numpy()

    for l in range(num_blocks):
        attn = model.image_encoder.blocks[l].attn
        dim = attn.qkv.weight.shape[1]
        head_dim = dim // num_heads

        theta_qkv = attn.qkv.weight.data.float().cpu().numpy()
        theta_proj = attn.proj.weight.data.float().cpu().numpy()
        has_bias = attn.qkv.bias is not None
        if has_bias:
            theta_qkv_b = attn.qkv.bias.data.float().cpu().numpy()

        F_qkv = f_or_ones(f"blocks.{l}.attn.qkv.weight", attn.qkv.weight.shape)
        F_proj = f_or_ones(f"blocks.{l}.attn.proj.weight", attn.proj.weight.shape)
        if has_bias:
            F_qkv_b = f_or_ones(f"blocks.{l}.attn.qkv.bias", attn.qkv.bias.shape)

        for bit_idx, bw in enumerate(bit_options):
            qkv_q = fake_quantize_per_channel(theta_qkv, bw)
            proj_q = fake_quantize_per_channel(theta_proj, bw)
            qkv_err = theta_qkv - qkv_q
            proj_err = theta_proj - proj_q
            if has_bias:
                qkv_b_q = fake_quantize_per_tensor(theta_qkv_b, bw)
                qkv_b_err = theta_qkv_b - qkv_b_q

            for h in range(num_heads):
                q = slice(h * head_dim, (h + 1) * head_dim)
                k = slice(dim + h * head_dim, dim + (h + 1) * head_dim)
                v = slice(2 * dim + h * head_dim, 2 * dim + (h + 1) * head_dim)
                p = slice(h * head_dim, (h + 1) * head_dim)

                err_parts = [qkv_err[q].reshape(-1), qkv_err[k].reshape(-1),
                             qkv_err[v].reshape(-1), proj_err[:, p].reshape(-1)]
                F_parts = [F_qkv[q].reshape(-1), F_qkv[k].reshape(-1),
                           F_qkv[v].reshape(-1), F_proj[:, p].reshape(-1)]
                if has_bias:
                    err_parts += [qkv_b_err[q], qkv_b_err[k], qkv_b_err[v]]
                    F_parts += [F_qkv_b[q], F_qkv_b[k], F_qkv_b[v]]

                err_g = np.concatenate(err_parts)
                F_g = np.concatenate(F_parts)
                head_costs[l * num_heads + h, bit_idx] = float(0.5 * (F_g * err_g ** 2).sum())

        mlp = model.image_encoder.blocks[l].mlp
        theta_l1w = mlp.lin1.weight.data.float().cpu().numpy()
        theta_l2w = mlp.lin2.weight.data.float().cpu().numpy()
        has_mlp_bias = mlp.lin1.bias is not None
        if has_mlp_bias:
            theta_l1b = mlp.lin1.bias.data.float().cpu().numpy()

        F_l1w = f_or_ones(f"blocks.{l}.mlp.lin1.weight", mlp.lin1.weight.shape)
        F_l2w = f_or_ones(f"blocks.{l}.mlp.lin2.weight", mlp.lin2.weight.shape)
        if has_mlp_bias:
            F_l1b = f_or_ones(f"blocks.{l}.mlp.lin1.bias", mlp.lin1.bias.shape)

        for bit_idx, bw in enumerate(bit_options):
            l1w_q = fake_quantize_per_channel(theta_l1w, bw)
            l2w_q = fake_quantize_per_channel(theta_l2w, bw)
            l1_err = theta_l1w - l1w_q
            l2_err = theta_l2w - l2w_q

            err_g = np.concatenate([l1_err, l2_err.T], axis=1)
            F_g = np.concatenate([F_l1w, F_l2w.T], axis=1)
            if has_mlp_bias:
                l1b_q = fake_quantize_per_tensor(theta_l1b, bw)
                l1b_err = theta_l1b - l1b_q
                err_g = np.concatenate([err_g, l1b_err[:, None]], axis=1)
                F_g = np.concatenate([F_g, F_l1b[:, None].astype(np.float32)], axis=1)

            sl = slice(l * mlp_dim, (l + 1) * mlp_dim)
            mlp_costs[sl, bit_idx] = 0.5 * (F_g * err_g ** 2).sum(axis=1)

    return head_costs, mlp_costs


def legacy_scores_from_costs(head_costs, mlp_costs, bit_options):
    bit_options = sorted(bit_options)
    weights = np.asarray([1.0 / b for b in bit_options], dtype=np.float64)
    weights = weights / weights.sum()
    return (head_costs * weights[None, :]).sum(axis=1), (mlp_costs * weights[None, :]).sum(axis=1)


def compute_block_cost_tables(
    model,
    fisher,
    bit_options,
    num_blocks=12,
    num_heads=12,
    weight_quant_granularity="per_tensor",
    include_bias_quant_error=False,
):
    """Per-block distortion matched to the deployed QuantLinear behavior."""
    bit_options = sorted(bit_options)
    attn_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    mlp_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)

    def f_or_ones(name, shape):
        if fisher is None:
            return np.ones(tuple(shape), dtype=np.float32)
        return fisher.get(name, torch.zeros(shape)).numpy()

    if weight_quant_granularity == "per_tensor":
        quantize_weight = fake_quantize_per_tensor
    elif weight_quant_granularity == "per_channel":
        quantize_weight = fake_quantize_per_channel
    else:
        raise ValueError(
            f"Unsupported weight_quant_granularity={weight_quant_granularity!r}"
        )

    for l in range(num_blocks):
        attn = model.image_encoder.blocks[l].attn
        theta_qkv = attn.qkv.weight.data.float().cpu().numpy()
        theta_proj = attn.proj.weight.data.float().cpu().numpy()
        F_qkv = f_or_ones(f"blocks.{l}.attn.qkv.weight", attn.qkv.weight.shape)
        F_proj = f_or_ones(f"blocks.{l}.attn.proj.weight", attn.proj.weight.shape)
        has_qkv_bias = attn.qkv.bias is not None
        has_proj_bias = attn.proj.bias is not None
        if has_qkv_bias:
            theta_qkv_b = attn.qkv.bias.data.float().cpu().numpy()
            F_qkv_b = f_or_ones(f"blocks.{l}.attn.qkv.bias", attn.qkv.bias.shape)
        if has_proj_bias:
            theta_proj_b = attn.proj.bias.data.float().cpu().numpy()
            F_proj_b = f_or_ones(f"blocks.{l}.attn.proj.bias", attn.proj.bias.shape)

        mlp = model.image_encoder.blocks[l].mlp
        theta_l1w = mlp.lin1.weight.data.float().cpu().numpy()
        theta_l2w = mlp.lin2.weight.data.float().cpu().numpy()
        F_l1w = f_or_ones(f"blocks.{l}.mlp.lin1.weight", mlp.lin1.weight.shape)
        F_l2w = f_or_ones(f"blocks.{l}.mlp.lin2.weight", mlp.lin2.weight.shape)
        has_l1_bias = mlp.lin1.bias is not None
        has_l2_bias = mlp.lin2.bias is not None
        if has_l1_bias:
            theta_l1b = mlp.lin1.bias.data.float().cpu().numpy()
            F_l1b = f_or_ones(f"blocks.{l}.mlp.lin1.bias", mlp.lin1.bias.shape)
        if has_l2_bias:
            theta_l2b = mlp.lin2.bias.data.float().cpu().numpy()
            F_l2b = f_or_ones(f"blocks.{l}.mlp.lin2.bias", mlp.lin2.bias.shape)

        for bit_idx, bw in enumerate(bit_options):
            qkv_err = theta_qkv - quantize_weight(theta_qkv, bw)
            proj_err = theta_proj - quantize_weight(theta_proj, bw)
            attn_cost = 0.5 * float((F_qkv * qkv_err ** 2).sum() + (F_proj * proj_err ** 2).sum())
            if include_bias_quant_error and has_qkv_bias:
                qkv_b_err = theta_qkv_b - fake_quantize_per_tensor(theta_qkv_b, bw)
                attn_cost += 0.5 * float((F_qkv_b * qkv_b_err ** 2).sum())
            if include_bias_quant_error and has_proj_bias:
                proj_b_err = theta_proj_b - fake_quantize_per_tensor(theta_proj_b, bw)
                attn_cost += 0.5 * float((F_proj_b * proj_b_err ** 2).sum())
            attn_costs[l, bit_idx] = attn_cost

            l1_err = theta_l1w - quantize_weight(theta_l1w, bw)
            l2_err = theta_l2w - quantize_weight(theta_l2w, bw)
            mlp_cost = 0.5 * float((F_l1w * l1_err ** 2).sum() + (F_l2w * l2_err ** 2).sum())
            if include_bias_quant_error and has_l1_bias:
                l1b_err = theta_l1b - fake_quantize_per_tensor(theta_l1b, bw)
                mlp_cost += 0.5 * float((F_l1b * l1b_err ** 2).sum())
            if include_bias_quant_error and has_l2_bias:
                l2b_err = theta_l2b - fake_quantize_per_tensor(theta_l2b, bw)
                mlp_cost += 0.5 * float((F_l2b * l2b_err ** 2).sum())
            mlp_costs[l, bit_idx] = mlp_cost

    return attn_costs, mlp_costs


def compute_linear_cost_tables(model, fisher, bit_options, num_blocks=12):
    """Per-linear-layer distortion D_g(b), matching QuantLinear bit-width granularity."""
    bit_options = sorted(bit_options)
    unit_names = ("qkv", "proj", "lin1", "lin2")
    unit_costs = np.zeros((num_blocks, len(unit_names), len(bit_options)), dtype=np.float64)
    unit_param_counts = np.zeros((num_blocks, len(unit_names)), dtype=np.float64)

    def f_or_ones(name, shape):
        if fisher is None:
            return np.ones(tuple(shape), dtype=np.float32)
        return fisher.get(name, torch.zeros(shape)).numpy()

    def fill_unit(block_idx, unit_idx, module, fisher_prefix):
        theta_w = module.weight.data.float().cpu().numpy()
        F_w = f_or_ones(fisher_prefix + ".weight", module.weight.shape)
        has_bias = module.bias is not None
        unit_param_counts[block_idx, unit_idx] = float(module.weight.numel() + (module.bias.numel() if has_bias else 0))
        if has_bias:
            theta_b = module.bias.data.float().cpu().numpy()
            F_b = f_or_ones(fisher_prefix + ".bias", module.bias.shape)
        for bit_idx, bw in enumerate(bit_options):
            w_err = theta_w - fake_quantize_per_channel(theta_w, bw)
            cost = 0.5 * float((F_w * w_err ** 2).sum())
            if has_bias:
                b_err = theta_b - fake_quantize_per_tensor(theta_b, bw)
                cost += 0.5 * float((F_b * b_err ** 2).sum())
            unit_costs[block_idx, unit_idx, bit_idx] = cost

    for l in range(num_blocks):
        block = model.image_encoder.blocks[l]
        fill_unit(l, 0, block.attn.qkv, f"blocks.{l}.attn.qkv")
        fill_unit(l, 1, block.attn.proj, f"blocks.{l}.attn.proj")
        fill_unit(l, 2, block.mlp.lin1, f"blocks.{l}.mlp.lin1")
        fill_unit(l, 3, block.mlp.lin2, f"blocks.{l}.mlp.lin2")

    return unit_costs, unit_param_counts, unit_names


def enforce_nonincreasing_costs(costs):
    """Algorithm 1, line 8, Eq. (6). Compute one suffix maximum per group.

    Columns are increasing weight bits. Scanning right to left raises a
    low-bit cost if any higher-bit candidate was worse on these images.
    Keep the raw probe table separately so the envelope is auditable.
    """
    fixed = np.asarray(costs, dtype=np.float64).copy()
    for bit_idx in range(fixed.shape[-1] - 2, -1, -1):
        fixed[..., bit_idx] = np.maximum(fixed[..., bit_idx], fixed[..., bit_idx + 1])
    return fixed


def cost_monotonicity_diagnostics(cost_tables, bit_options, unit_names=None, max_examples=20, tol=1e-12):
    """Check D(2) >= D(3) >= ... for one or more cost tables."""
    bit_options = [int(b) for b in bit_options]
    examples = []
    total_units = 0
    units_with_violation = 0
    violation_edges = 0
    max_violation = 0.0

    def default_name(prefix, idx):
        if len(idx) == 1:
            return f"{prefix}[{idx[0]}]"
        if len(idx) == 2 and unit_names is not None and idx[1] < len(unit_names):
            return f"block{idx[0]:02d}.{unit_names[idx[1]]}"
        if len(idx) == 2:
            return f"{prefix}.block{idx[0]:02d}.{idx[1]}"
        return f"{prefix}{idx}"

    for prefix, table in cost_tables:
        arr = np.asarray(table, dtype=np.float64)
        if arr.size == 0 or arr.shape[-1] != len(bit_options):
            continue
        for idx in np.ndindex(arr.shape[:-1]):
            total_units += 1
            row = arr[idx]
            unit_bad = False
            for bit_idx in range(len(bit_options) - 1):
                low = float(row[bit_idx])
                high = float(row[bit_idx + 1])
                delta = high - low
                if delta > tol:
                    unit_bad = True
                    violation_edges += 1
                    max_violation = max(max_violation, float(delta))
                    if len(examples) < max_examples:
                        examples.append({
                            "unit": default_name(prefix, idx),
                            "lower_bit": bit_options[bit_idx],
                            "higher_bit": bit_options[bit_idx + 1],
                            "lower_cost": low,
                            "higher_cost": high,
                            "violation": float(delta),
                        })
            if unit_bad:
                units_with_violation += 1

    return {
        "expected": "D(low_bit) >= D(high_bit)",
        "bit_options": bit_options,
        "total_units": int(total_units),
        "units_with_violation": int(units_with_violation),
        "violation_edges": int(violation_edges),
        "max_violation": float(max_violation),
        "examples": examples,
    }


def make_cost_table_payload(allocation_unit, head_costs, mlp_costs, unit_names=None, max_fine_rows=0):
    if head_costs is None:
        return None
    if allocation_unit == "block":
        return {
            "attn_costs": np.asarray(head_costs, dtype=np.float64).tolist(),
            "mlp_costs": np.asarray(mlp_costs, dtype=np.float64).tolist() if mlp_costs is not None else None,
        }
    if allocation_unit == "linear":
        return {
            "unit_names": list(unit_names) if unit_names is not None else None,
            "unit_costs": np.asarray(head_costs, dtype=np.float64).tolist(),
        }
    if max_fine_rows and np.asarray(head_costs).shape[0] <= max_fine_rows:
        return {
            "head_costs": np.asarray(head_costs, dtype=np.float64).tolist(),
            "mlp_costs": np.asarray(mlp_costs, dtype=np.float64).tolist() if mlp_costs is not None else None,
        }
    return {"skipped": "fine-grained cost table is too large for results.json"}


def true_marginal_allocation(model, head_costs, mlp_costs, bit_options, target_avg, num_blocks=12, num_heads=12, protected=None):
    """Reduce bitwidths by smallest actual marginal distortion increase per saved parameter-bit."""
    import heapq
    if protected is None:
        protected = []
    bit_options = sorted(bit_options)
    bit_to_pos = {b: i for i, b in enumerate(bit_options)}
    mlp_dim = model.image_encoder.blocks[0].mlp.lin1.weight.shape[0]
    max_bit = max(bit_options)

    head_bits = np.full(num_blocks * num_heads, max_bit, dtype=np.int32)
    neuron_bits = np.full(num_blocks * mlp_dim, max_bit, dtype=np.int32)
    for b in protected:
        head_bits[b*num_heads:(b+1)*num_heads] = max_bit
        neuron_bits[b*mlp_dim:(b+1)*mlp_dim] = max_bit

    pp_h = 4 * 64 * 768
    pp_n = 2 * 768 + 1
    total_params = (num_blocks * num_heads) * pp_h + (num_blocks * mlp_dim) * pp_n

    def avg_bits(hb, nb):
        return ((hb.astype(np.float64) * pp_h).sum() + (nb.astype(np.float64) * pp_n).sum()) / total_params

    def push_next(heap, typ, idx, current_bit):
        pos = bit_to_pos[int(current_bit)]
        if pos <= 0:
            return
        next_bit = bit_options[pos - 1]
        costs = head_costs if typ == "h" else mlp_costs
        pp = pp_h if typ == "h" else pp_n
        delta_dist = float(costs[idx, pos - 1] - costs[idx, pos])
        bits_saved = float((current_bit - next_bit) * pp)
        rho = delta_dist / max(bits_saved, 1e-12)
        heapq.heappush(heap, (rho, typ, idx, next_bit))

    current = avg_bits(head_bits, neuron_bits)
    print(f"  Initial avg_bits: {current:.2f}")
    heap = []
    for i in range(num_blocks * num_heads):
        if i // num_heads not in protected:
            push_next(heap, "h", i, max_bit)
    for i in range(num_blocks * mlp_dim):
        if i // mlp_dim not in protected:
            push_next(heap, "n", i, max_bit)

    n_reduced = 0
    while current > target_avg and heap:
        rho, typ, idx, nb = heapq.heappop(heap)
        old_bit = int(head_bits[idx]) if typ == "h" else int(neuron_bits[idx])
        if old_bit <= nb:
            continue
        pp = pp_h if typ == "h" else pp_n
        next_current = current - (old_bit - nb) * pp / total_params
        if next_current < target_avg and abs(next_current - target_avg) > abs(current - target_avg):
            break

        if typ == "h":
            head_bits[idx] = nb
            push_next(heap, "h", idx, nb)
        else:
            neuron_bits[idx] = nb
            push_next(heap, "n", idx, nb)
        current = next_current
        n_reduced += 1
        if n_reduced % 1000 == 0:
            print(f"  Reduced {n_reduced} components, avg_bits={current:.2f}")

    print(f"  Final avg_bits: {current:.2f} ({n_reduced} reductions)")
    return head_bits, neuron_bits


def true_marginal_block_allocation(model, attn_costs, mlp_costs, bit_options, target_avg, num_blocks=12, num_heads=12, protected=None, protected_bit=None):
    """Block-level true marginal allocation for the actual attn/mlp QuantLinear replacement units."""
    import heapq
    if protected is None:
        protected = []
    bit_options = sorted(bit_options)
    bit_to_pos = {b: i for i, b in enumerate(bit_options)}
    mlp_dim = model.image_encoder.blocks[0].mlp.lin1.weight.shape[0]
    max_bit = max(bit_options)
    if protected_bit is None:
        protected_bit = max_bit

    attn_bits = np.full(num_blocks, max_bit, dtype=np.int32)
    mlp_bits = np.full(num_blocks, max_bit, dtype=np.int32)
    for b in protected:
        attn_bits[b] = protected_bit
        mlp_bits[b] = protected_bit

    pp_head = 4 * 64 * 768
    pp_attn = num_heads * pp_head
    pp_mlp = mlp_dim * (2 * 768 + 1)
    total_params = num_blocks * (pp_attn + pp_mlp)

    def avg_bits(ab, mb):
        return ((ab.astype(np.float64) * pp_attn).sum() + (mb.astype(np.float64) * pp_mlp).sum()) / total_params

    def push_next(heap, typ, block_idx, current_bit):
        pos = bit_to_pos[int(current_bit)]
        if pos <= 0:
            return
        next_bit = bit_options[pos - 1]
        costs = attn_costs if typ == "attn" else mlp_costs
        pp = pp_attn if typ == "attn" else pp_mlp
        delta_dist = float(costs[block_idx, pos - 1] - costs[block_idx, pos])
        bits_saved = float((current_bit - next_bit) * pp)
        rho = delta_dist / max(bits_saved, 1e-12)
        heapq.heappush(heap, (rho, typ, block_idx, next_bit))

    current = avg_bits(attn_bits, mlp_bits)
    print(f"  Initial block avg_bits: {current:.4f}")
    heap = []
    for b in range(num_blocks):
        if b not in protected:
            push_next(heap, "attn", b, max_bit)
            push_next(heap, "mlp", b, max_bit)

    n_reduced = 0
    while current > target_avg and heap:
        rho, typ, block_idx, next_bit = heapq.heappop(heap)
        old_bit = int(attn_bits[block_idx]) if typ == "attn" else int(mlp_bits[block_idx])
        if old_bit <= next_bit:
            continue
        pp = pp_attn if typ == "attn" else pp_mlp
        next_current = current - (old_bit - next_bit) * pp / total_params
        if next_current < target_avg:
            break

        if typ == "attn":
            attn_bits[block_idx] = next_bit
            push_next(heap, "attn", block_idx, next_bit)
        else:
            mlp_bits[block_idx] = next_bit
            push_next(heap, "mlp", block_idx, next_bit)
        current = next_current
        n_reduced += 1
        print(f"  Block reduction {n_reduced:02d}: block={block_idx} {typ}->{next_bit}, avg_bits={current:.4f}")

    print(f"  Final block avg_bits: {current:.4f} ({n_reduced} reductions)")
    return attn_bits, mlp_bits


def dp_block_allocation(
    model,
    attn_costs,
    mlp_costs,
    bit_options,
    target_avg,
    num_blocks=12,
    num_heads=12,
    protected=None,
    protected_bit=None,
    return_metadata=False,
):
    """Exact multiple-choice knapsack over block attn/mlp quantization units.

    Greedy marginal reduction is fast but can be suboptimal when bit choices are wide
    or protected blocks consume much of the budget. This DP solves the same quant
    allocation objective used by true_marginal_block_allocation exactly after
    scaling the bit-param budget by gcd(param_counts).
    """
    import math
    if protected is None:
        protected = []
    protected = set(protected)
    bit_options = sorted(bit_options)
    bit_to_pos = {b: i for i, b in enumerate(bit_options)}
    max_bit = max(bit_options)
    if protected_bit is None:
        protected_bit = max_bit
    if protected_bit not in bit_to_pos:
        raise ValueError("protected_bit must be in bit_options")

    parameter_counts = block_weight_parameter_counts(
        model.image_encoder, expected_blocks=num_blocks
    )
    count_vector = []
    for block_idx in range(num_blocks):
        row = parameter_counts[str(block_idx)]
        count_vector.extend(
            [int(row["attn_weight_params"]), int(row["mlp_weight_params"])]
        )
    total_params = int(sum(count_vector))
    # Algorithm 1, line 10, Eq. (7). Divide every count p_g by the same
    # GCD. This preserves the integer budget and keeps the DP table small.
    scale = count_vector[0]
    for count in count_vector[1:]:
        scale = math.gcd(scale, count)
    budget = int(math.floor(target_avg * total_params / scale + 1e-9))

    fixed_weight = 0
    fixed_cost = 0.0
    variable_units = []
    for block_idx in range(num_blocks):
        row = parameter_counts[str(block_idx)]
        for typ, pp, costs in (
            ("attn", int(row["attn_weight_params"]), attn_costs[block_idx]),
            ("mlp", int(row["mlp_weight_params"]), mlp_costs[block_idx]),
        ):
            if block_idx in protected:
                bit = int(protected_bit)
                fixed_weight += bit * (pp // scale)
                fixed_cost += float(costs[bit_to_pos[bit]])
            else:
                choices = []
                for bit in bit_options:
                    choices.append((int(bit), int(bit * (pp // scale)), float(costs[bit_to_pos[bit]])))
                variable_units.append((typ, block_idx, choices))

    rem_budget = budget - fixed_weight
    if rem_budget < 0:
        raise ValueError(
            f"Protected block budget exceeds target: protected_weight={fixed_weight}, budget={budget}"
        )

    # Eq. (7). For each used budget, keep the cheapest prefix of group
    # choices. Adding b consumes b*p_g/scale and adds the envelope cost.
    # Tuples break equal-cost ties deterministically in group order.
    dp = {0: (0.0, tuple())}
    for _, _, choices in variable_units:
        nxt = {}
        for used, (cost, path) in dp.items():
            for bit, weight, add_cost in choices:
                new_used = used + weight
                if new_used > rem_budget:
                    continue
                new_cost = cost + add_cost
                new_path = path + (bit,)
                old = nxt.get(new_used)
                if old is None or (new_cost, new_path) < (old[0], old[1]):
                    nxt[new_used] = (new_cost, new_path)
        if not nxt:
            raise ValueError("No feasible DP allocation under target_avg_bits")
        dp = nxt

    tolerance = 1e-3
    # For MedSAM AvgW3 the all-three path is feasible. The tolerance is
    # smaller than one budget step for these 24 groups. The generic
    # fallback below marks an unattainable target in the returned record.
    exact_states = [
        item
        for item in dp.items()
        if abs(
            (fixed_weight + item[0]) * scale / float(total_params)
            - float(target_avg)
        ) <= tolerance
    ]
    if exact_states:
        best_used, (best_cost, best_path) = min(
            exact_states, key=lambda kv: (kv[1][0], -kv[0], kv[1][1])
        )
        exact_target_feasible = True
    else:
        best_used, (best_cost, best_path) = min(
            dp.items(),
            key=lambda kv: (
                abs(
                    (fixed_weight + kv[0]) * scale / float(total_params)
                    - float(target_avg)
                ),
                kv[1][0],
                -kv[0],
                kv[1][1],
            ),
        )
        exact_target_feasible = False
    attn_bits = np.full(num_blocks, int(protected_bit), dtype=np.int32)
    mlp_bits = np.full(num_blocks, int(protected_bit), dtype=np.int32)
    for (typ, block_idx, _), bit in zip(variable_units, best_path):
        if typ == "attn":
            attn_bits[block_idx] = bit
        else:
            mlp_bits[block_idx] = bit

    used_budget = fixed_weight + best_used
    realized_avg = used_budget * scale / float(total_params)
    realized_error = abs(realized_avg - float(target_avg))
    metadata = {
        "target_average_bits": float(target_avg),
        "realized_average_bits": float(realized_avg),
        "absolute_error": float(realized_error),
        "tolerance": tolerance,
        "exact_target_feasible": bool(exact_target_feasible),
        "group_parameter_counts": parameter_counts,
        "total_quantized_weight_parameters": int(total_params),
        "dp_scale_gcd": int(scale),
        "scaled_budget": int(budget),
        "scaled_used_budget": int(used_budget),
        "scaled_budget_slack": int(budget - used_budget),
        "selected_total_cost": float(best_cost + fixed_cost),
        "tie_break_rule": "min_cost_then_max_used_budget_then_lexicographically_low_bits",
        "bias_in_weight_storage_average": False,
    }
    print(
        f"  DP block allocation: avg_bits={realized_avg:.4f}, "
        f"cost={best_cost + fixed_cost:.6e}, states={len(dp)}, scale={scale}"
    )
    if return_metadata:
        return attn_bits, mlp_bits, metadata
    return attn_bits, mlp_bits


def dp_linear_allocation(unit_costs, unit_param_counts, bit_options, target_avg, protected=None, protected_bit=None):
    """Exact multiple-choice knapsack over qkv/proj/lin1/lin2 units."""
    import math
    from functools import reduce
    if protected is None:
        protected = []
    protected = set(protected)
    bit_options = sorted(bit_options)
    bit_to_pos = {b: i for i, b in enumerate(bit_options)}
    max_bit = max(bit_options)
    if protected_bit is None:
        protected_bit = max_bit
    if protected_bit not in bit_to_pos:
        raise ValueError("protected_bit must be in bit_options")

    num_blocks, num_units = unit_param_counts.shape
    counts = [int(round(x)) for x in unit_param_counts.reshape(-1).tolist() if x > 0]
    if not counts:
        raise ValueError("Empty linear unit_param_counts")
    scale = reduce(math.gcd, counts)
    total_params = int(round(float(unit_param_counts.sum())))
    budget = int(math.floor(target_avg * total_params / scale + 1e-9))

    fixed_weight = 0
    fixed_cost = 0.0
    variable_units = []
    for block_idx in range(num_blocks):
        for unit_idx in range(num_units):
            pp = int(round(float(unit_param_counts[block_idx, unit_idx])))
            costs = unit_costs[block_idx, unit_idx]
            if block_idx in protected:
                bit = int(protected_bit)
                fixed_weight += bit * (pp // scale)
                fixed_cost += float(costs[bit_to_pos[bit]])
            else:
                choices = []
                for bit in bit_options:
                    choices.append((int(bit), int(bit * (pp // scale)), float(costs[bit_to_pos[bit]])))
                variable_units.append((block_idx, unit_idx, choices))

    rem_budget = budget - fixed_weight
    if rem_budget < 0:
        raise ValueError(
            f"Protected linear-unit budget exceeds target: protected_weight={fixed_weight}, budget={budget}"
        )

    dp = {0: (0.0, tuple())}
    for _, _, choices in variable_units:
        nxt = {}
        for used, (cost, path) in dp.items():
            for bit, weight, add_cost in choices:
                new_used = used + weight
                if new_used > rem_budget:
                    continue
                new_cost = cost + add_cost
                old = nxt.get(new_used)
                if old is None or new_cost < old[0]:
                    nxt[new_used] = (new_cost, path + (bit,))
        if not nxt:
            raise ValueError("No feasible linear DP allocation under target_avg_bits")
        dp = nxt

    best_used, (best_cost, best_path) = min(dp.items(), key=lambda kv: (kv[1][0], -kv[0]))
    unit_bits = np.full(unit_param_counts.shape, int(protected_bit), dtype=np.int32)
    for (block_idx, unit_idx, _), bit in zip(variable_units, best_path):
        unit_bits[block_idx, unit_idx] = bit

    realized_avg = (fixed_weight + best_used) * scale / float(total_params)
    print(
        f"  DP linear allocation: avg_bits={realized_avg:.4f}, "
        f"cost={best_cost + fixed_cost:.6e}, states={len(dp)}, scale={scale}"
    )
    return unit_bits


def true_marginal_linear_allocation(unit_costs, unit_param_counts, bit_options, target_avg, protected=None, protected_bit=None):
    """True marginal allocation over qkv/proj/lin1/lin2 units."""
    import heapq
    if protected is None:
        protected = []
    bit_options = sorted(bit_options)
    bit_to_pos = {b: i for i, b in enumerate(bit_options)}
    max_bit = max(bit_options)
    if protected_bit is None:
        protected_bit = max_bit

    unit_bits = np.full(unit_param_counts.shape, max_bit, dtype=np.int32)
    for b in protected:
        unit_bits[b, :] = protected_bit

    total_params = float(unit_param_counts.sum())

    def avg_bits(bits):
        return float((bits.astype(np.float64) * unit_param_counts).sum() / total_params)

    def push_next(heap, block_idx, unit_idx, current_bit):
        pos = bit_to_pos[int(current_bit)]
        if pos <= 0:
            return
        next_bit = bit_options[pos - 1]
        delta_dist = float(unit_costs[block_idx, unit_idx, pos - 1] - unit_costs[block_idx, unit_idx, pos])
        bits_saved = float((current_bit - next_bit) * unit_param_counts[block_idx, unit_idx])
        rho = delta_dist / max(bits_saved, 1e-12)
        heapq.heappush(heap, (rho, block_idx, unit_idx, next_bit))

    current = avg_bits(unit_bits)
    print(f"  Initial linear avg_bits: {current:.4f}")
    heap = []
    for b in range(unit_bits.shape[0]):
        if b in protected:
            continue
        for u in range(unit_bits.shape[1]):
            push_next(heap, b, u, max_bit)

    n_reduced = 0
    while current > target_avg and heap:
        rho, block_idx, unit_idx, next_bit = heapq.heappop(heap)
        old_bit = int(unit_bits[block_idx, unit_idx])
        if old_bit <= next_bit:
            continue
        next_current = current - (old_bit - next_bit) * unit_param_counts[block_idx, unit_idx] / total_params
        if next_current < target_avg:
            break
        unit_bits[block_idx, unit_idx] = next_bit
        push_next(heap, block_idx, unit_idx, next_bit)
        current = next_current
        n_reduced += 1
        print(f"  Linear reduction {n_reduced:02d}: block={block_idx} unit={unit_idx}->{next_bit}, avg_bits={current:.4f}")

    print(f"  Final linear avg_bits: {current:.4f} ({n_reduced} reductions)")
    return unit_bits


def marginal_allocation(model, head_scores, mlp_scores, bit_options, target_avg, num_blocks=12, num_heads=12, protected=None):
    """
    Marginal boundary-leverage allocation for QUANTIZATION.
    Uses quantization-aware scores (F * err²) from compute_scores,
    NOT pruning-style F * θ².

    D_g = head_scores[i] or mlp_scores[i] (quantization sensitivity)
    ΔC_g = bits saved by reducing to next lower bit
    ρ_g = D_g / ΔC_g → reduce smallest ρ first
    """
    import heapq
    if protected is None: protected = []
    bit_options = sorted(bit_options)
    mlp_dim = model.image_encoder.blocks[0].mlp.lin1.weight.shape[0]
    max_bit, min_bit = max(bit_options), min(bit_options)

    head_bits = np.full(num_blocks * num_heads, max_bit, dtype=np.int32)
    neuron_bits = np.full(num_blocks * mlp_dim, max_bit, dtype=np.int32)
    for b in protected:
        head_bits[b*num_heads:(b+1)*num_heads] = max_bit
        neuron_bits[b*mlp_dim:(b+1)*mlp_dim] = max_bit

    # Use precomputed quantization-aware scores directly
    h_dg = head_scores.astype(np.float64)
    n_dg = mlp_scores.astype(np.float64)

    pp_h = 4 * 64 * 768
    pp_n = 2 * 768 + 1
    total_params = (num_blocks * num_heads) * pp_h + (num_blocks * mlp_dim) * pp_n

    def avg_bits(hb, nb):
        return ((hb.astype(np.float64) * pp_h).sum() + (nb.astype(np.float64) * pp_n).sum()) / total_params

    current = avg_bits(head_bits, neuron_bits)
    print(f"  Initial avg_bits: {current:.2f}")

    # Build min-heap: (rho, type, index, next_bit)
    # type: 'h' = head, 'n' = neuron
    heap = []
    for i in range(num_blocks * num_heads):
        if i // num_heads in protected: continue
        cb = int(head_bits[i])
        pos = bit_options.index(cb)
        if pos > 0:
            nb = bit_options[pos - 1]
            rho = h_dg[i] / (cb - nb + 1e-12)
            heapq.heappush(heap, (rho, 'h', i, nb))

    for i in range(num_blocks * mlp_dim):
        if i // mlp_dim in protected: continue
        cb = int(neuron_bits[i])
        pos = bit_options.index(cb)
        if pos > 0:
            nb = bit_options[pos - 1]
            rho = n_dg[i] / (cb - nb + 1e-12)
            heapq.heappush(heap, (rho, 'n', i, nb))

    def reduction_delta(typ, old_bit, new_bit):
        pp = pp_h if typ == 'h' else pp_n
        return (old_bit - new_bit) * pp / total_params

    n_reduced = 0
    while current > target_avg and heap:
        # Pop one valid reduction at a time so discrete tied groups do not
        # overshoot the requested average-bit budget.
        item = None
        while heap:
            rho, typ, idx, nb = heapq.heappop(heap)
            if typ == 'h':
                if int(head_bits[idx]) > nb:
                    item = (rho, typ, idx, nb)
                    break
            else:
                if int(neuron_bits[idx]) > nb:
                    item = (rho, typ, idx, nb)
                    break
        if item is None:
            break

        rho, typ, idx, nb = item
        old_bit = int(head_bits[idx]) if typ == 'h' else int(neuron_bits[idx])
        next_current = current - reduction_delta(typ, old_bit, nb)
        if next_current < target_avg and abs(next_current - target_avg) > abs(current - target_avg):
            break

        if typ == 'h':
            head_bits[idx] = nb
            pos = bit_options.index(nb)
            if pos > 0:
                nnb = bit_options[pos - 1]
                heapq.heappush(heap, (h_dg[idx] / (nb - nnb + 1e-12), 'h', idx, nnb))
        else:
            neuron_bits[idx] = nb
            pos = bit_options.index(nb)
            if pos > 0:
                nnb = bit_options[pos - 1]
                heapq.heappush(heap, (n_dg[idx] / (nb - nnb + 1e-12), 'n', idx, nnb))

        n_reduced += 1
        current = next_current
        if n_reduced % 1000 == 0:
            print(f"  Reduced {n_reduced} components, avg_bits={current:.2f}")

    print(f"  Final avg_bits: {current:.2f} ({n_reduced} reductions)")
    return head_bits, neuron_bits


def build_loaders(
    roots, names, cal_sizes, cal_bs, train_bs, eval_bs, recovery_bs,
    split_seed, loader_seed, nw, calibration_seed=43,
    calibration_order="balanced",
):
    """Build calibration-source and held-out eval splits.

    PTQ-only runs consume only the selected calibration subsets and held-out
    evaluation subsets. The wider 80% source pool and train loader are retained
    solely for explicit recovery/full-finetune protocols.
    """
    eval_runtime = get_evaluation_runtime()
    eval_scope = eval_runtime['scope']
    exclude_sizes = eval_runtime.get('exclude_calibration_sizes')
    sample_limits = eval_runtime.get('sample_limits_per_dataset')
    if eval_scope == 'all_non_calibration' and len(exclude_sizes or []) != len(roots):
        raise ValueError(
            '--eval_exclude_calibration_sizes must match the number of datasets'
        )
    if sample_limits is not None and len(sample_limits) != len(roots):
        raise ValueError(
            '--eval_sample_limits_per_dataset must match the number of datasets'
        )
    eval_loader_kwargs = {
        'num_workers': nw,
        'pin_memory': True,
        'worker_init_fn': None,
    }
    if nw > 0:
        eval_loader_kwargs.update({
            'persistent_workers': bool(eval_runtime['persistent_workers']),
            'prefetch_factor': int(eval_runtime['prefetch_factor']),
        })

    def seed_worker(worker_id):
        worker_seed = loader_seed + 1009 * (worker_id + 1)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    per_ds_cal, per_ds_eval, cal_subsets, train_subsets = [], [], [], []
    for dataset_index, (root, name, nc) in enumerate(zip(roots, names, cal_sizes)):
        cal_ds = PolypDataset(root, bbox_shift=0, image_size=1024)
        train_ds = PolypDataset(root, bbox_shift=5, image_size=1024)
        eval_ds = PolypDataset(root, bbox_shift=0, image_size=1024)
        n = len(train_ds)
        gen = torch.Generator().manual_seed(split_seed)
        idx = torch.randperm(n, generator=gen).tolist()
        n_train = max(1, int(round(n * 0.8)))
        train_idx = idx[:n_train]
        heldout_eval_idx = idx[n_train:]
        cal_idx = _select_calibration_indices(
            train_idx,
            nc,
            calibration_seed=calibration_seed,
            dataset_index=dataset_index,
        )

        if eval_scope == 'heldout_20pct':
            eval_idx = heldout_eval_idx
            excluded_calibration_set = set(cal_idx)
        elif eval_scope == 'all_non_calibration':
            excluded_count = int(exclude_sizes[dataset_index])
            if excluded_count > len(cal_idx):
                raise ValueError('Evaluation exclusion exceeds calibration source size')
            excluded_calibration_set = set(cal_idx[:excluded_count])
            eval_idx = [index for index in idx if index not in excluded_calibration_set]
        else:
            raise ValueError(f'Unsupported evaluation scope: {eval_scope}')
        if excluded_calibration_set.intersection(eval_idx):
            raise RuntimeError('Calibration and evaluation indices overlap')
        evaluation_population_count = len(eval_idx)
        if sample_limits is not None:
            eval_idx = eval_idx[:int(sample_limits[dataset_index])]

        cal_subset = Subset(cal_ds, cal_idx)
        train_subset = Subset(train_ds, train_idx)
        eval_subset = Subset(eval_ds, eval_idx)
        cal_subsets.append(cal_subset)
        train_subsets.append(train_subset)
        per_ds_cal.append(DataLoader(cal_subset, batch_size=cal_bs, shuffle=False, num_workers=nw,
                                     pin_memory=True, worker_init_fn=seed_worker))
        eval_loader_kwargs['worker_init_fn'] = seed_worker
        eval_loader = DataLoader(
            eval_subset,
            batch_size=eval_bs,
            shuffle=False,
            **eval_loader_kwargs,
        )
        eval_loader.eval_metadata = {
            'scope': eval_scope,
            'dataset': name,
            'total': n,
            'calibration_count': len(cal_idx),
            'excluded_calibration_count': len(excluded_calibration_set),
            'calibration_source_count': len(cal_idx),
            'evaluation_count': len(eval_idx),
            'evaluation_population_count': evaluation_population_count,
            'debug_sample_limit': (
                None if sample_limits is None else int(sample_limits[dataset_index])
            ),
            'calibration_sha1': hashlib.sha1(','.join(map(str, cal_idx)).encode()).hexdigest()[:16],
            'evaluation_sha1': hashlib.sha1(','.join(map(str, eval_idx)).encode()).hexdigest()[:16],
        }
        per_ds_eval.append(eval_loader)
        print(f"    [{name}] total={n} train={len(train_idx)} val/test={len(eval_idx)} cal={nc}")

    combined_cal_base = ConcatDataset(cal_subsets)
    if calibration_order == "concat":
        combined_cal = combined_cal_base
    elif calibration_order == "balanced":
        combined_cal = Subset(
            combined_cal_base,
            _round_robin_concat_indices([len(dataset) for dataset in cal_subsets]),
        )
    else:
        raise ValueError(
            f"Unsupported calibration_order={calibration_order!r}; expected concat or balanced"
        )
    combined_train = ConcatDataset(train_subsets)
    cal_loader = DataLoader(combined_cal, batch_size=recovery_bs, shuffle=False, num_workers=nw,
                            pin_memory=True, worker_init_fn=seed_worker)
    train_gen = torch.Generator().manual_seed(loader_seed + 100003)
    train_loader = DataLoader(
        combined_train, batch_size=train_bs, shuffle=True, num_workers=nw,
        pin_memory=True, drop_last=True, generator=train_gen,
        worker_init_fn=seed_worker)
    print(
        f"    [combined cal] n={len(combined_cal)} recovery_bs={recovery_bs} "
        f"order={calibration_order}"
    )
    print(f"    [combined train] n={len(combined_train)}  train_bs={train_bs}")
    return per_ds_cal, per_ds_eval, combined_cal, cal_loader, train_loader


def split_fingerprint(roots, names, cal_sizes, split_seed, calibration_seed=43):
    eval_runtime = get_evaluation_runtime()
    eval_scope = eval_runtime['scope']
    exclude_sizes = eval_runtime.get('exclude_calibration_sizes')
    sample_limits = eval_runtime.get('sample_limits_per_dataset')
    if eval_scope == 'all_non_calibration' and len(exclude_sizes or []) != len(roots):
        raise ValueError(
            '--eval_exclude_calibration_sizes must match the number of datasets'
        )
    if sample_limits is not None and len(sample_limits) != len(roots):
        raise ValueError(
            '--eval_sample_limits_per_dataset must match the number of datasets'
        )
    info = {
        'evaluation_scope': eval_scope,
        "split_seed": int(split_seed),
        "calibration_seed": (
            None if calibration_seed is None else int(calibration_seed)
        ),
        "datasets": {},
    }
    for dataset_index, (root, name, nc) in enumerate(zip(roots, names, cal_sizes)):
        n = len(PolypDataset(root, bbox_shift=0, image_size=1024))
        gen = torch.Generator().manual_seed(split_seed)
        idx = torch.randperm(n, generator=gen).tolist()
        n_train = max(1, int(round(n * 0.8)))
        train_idx = idx[:n_train]
        heldout_eval_idx = idx[n_train:]
        cal_idx = _select_calibration_indices(
            train_idx,
            nc,
            calibration_seed=calibration_seed,
            dataset_index=dataset_index,
        )

        if eval_scope == 'heldout_20pct':
            eval_idx = heldout_eval_idx
            excluded_calibration_set = set(cal_idx)
        elif eval_scope == 'all_non_calibration':
            excluded_count = int(exclude_sizes[dataset_index])
            if excluded_count > len(cal_idx):
                raise ValueError('Evaluation exclusion exceeds calibration source size')
            excluded_calibration_set = set(cal_idx[:excluded_count])
            eval_idx = [index for index in idx if index not in excluded_calibration_set]
        else:
            raise ValueError(f'Unsupported evaluation scope: {eval_scope}')
        evaluation_population_count = len(eval_idx)
        if sample_limits is not None:
            eval_idx = eval_idx[:int(sample_limits[dataset_index])]

        def digest(vals):
            raw = ",".join(map(str, vals)).encode("utf-8")
            return hashlib.sha1(raw).hexdigest()[:16]

        info["datasets"][name] = {
            "total": int(n),
            "train": int(len(train_idx)),
            "eval": int(len(eval_idx)),
            "evaluation_population_count": int(evaluation_population_count),
            "debug_sample_limit": (
                None if sample_limits is None else int(sample_limits[dataset_index])
            ),
            "cal": int(len(cal_idx)),
            "excluded_calibration_count": int(len(excluded_calibration_set)),
            "train_sha1": digest(train_idx),
            "eval_sha1": digest(eval_idx),
            "cal_sha1": digest(cal_idx),
            "calibration_seed": (
                None if calibration_seed is None else int(calibration_seed)
            ),
        }
    return info


def calibration_fingerprint_matches(source, current):
    '''Compare only split and calibration identity, not evaluation scope.'''
    if not isinstance(source, dict) or not isinstance(current, dict):
        return False
    if source.get('split_seed') != current.get('split_seed'):
        return False
    if source.get('calibration_seed') != current.get('calibration_seed'):
        return False
    source_datasets = source.get('datasets', {})
    current_datasets = current.get('datasets', {})
    if set(source_datasets) != set(current_datasets):
        return False
    fields = ('total', 'cal', 'cal_sha1')
    return all(
        all(source_datasets[name].get(field) == current_datasets[name].get(field)
            for field in fields)
        for name in current_datasets
    )


def compute_cal_freq_weights(cal_dataset):
    k3 = torch.ones(1, 1, 3, 3)
    weights = []
    for i in range(len(cal_dataset)):
        mask = cal_dataset[i]["mask_256"][0].float()
        m4d = mask[None, None]
        dilated = F.conv2d(m4d, k3, padding=1).clamp(0, 1)
        eroded = 1.0 - F.conv2d(1.0 - m4d, k3, padding=1).clamp(0, 1)
        boundary = (dilated - eroded).squeeze()
        weights.append(max(boundary.sum().item() / (mask.sum().item() ** 0.5 + 1.0), 1e-4))
    return np.asarray(weights, dtype=np.float32)


def compute_omega_freq(cal_dataset):
    omega = np.zeros(len(cal_dataset), dtype=np.float32)
    for i in range(len(cal_dataset)):
        m = cal_dataset[i]["mask_256"][0].float().numpy()
        if m.sum() == 0:
            continue
        ft = np.fft.rfft2(m)
        fy, fx = np.fft.fftfreq(m.shape[0]), np.fft.rfftfreq(m.shape[1])
        high = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) > 0.25
        omega[i] = float((np.abs(ft) * high).sum() / (np.abs(ft).sum() + 1e-12))
    return omega


# ---------------------------------------------------------------------------
# Evaluation, QAT, FT, Replace encoder (same as complete_version.py)
# ---------------------------------------------------------------------------

def _safe_cache_component(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('._') or 'case'


def _prediction_cache_path(runtime, evaluation_id, dataset_name, case_name):
    root = runtime.get('prediction_dir')
    key = runtime.get('prediction_key')
    if not root or not key or not evaluation_id:
        return None
    return os.path.join(
        root,
        _safe_cache_component(key),
        _safe_cache_component(evaluation_id),
        _safe_cache_component(dataset_name),
        _safe_cache_component(case_name) + '.npz',
    )


def _load_packed_prediction(path):
    with np.load(path, allow_pickle=False) as payload:
        shape = tuple(int(value) for value in payload['shape'])
        flat = np.unpackbits(payload['packed'], count=int(np.prod(shape)))
    return flat.reshape(shape).astype(np.uint8, copy=False)


def _save_packed_prediction(path, prediction):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + f'.tmp.{os.getpid()}'
    with open(temporary, 'wb') as handle:
        np.savez_compressed(
            handle,
            packed=np.packbits(prediction.reshape(-1)),
            shape=np.asarray(prediction.shape, dtype=np.int32),
        )
    os.replace(temporary, path)


def _metric_job(prediction, ground_truth, prediction_path=None):
    if prediction_path is not None and not os.path.exists(prediction_path):
        _save_packed_prediction(prediction_path, prediction)
    return compute_all_metrics(prediction, ground_truth)


@torch.inference_mode()
def eval_all(model, loaders, names, device, max_batches=None, empty_cache=None,
             evaluation_id=None):
    global _EVALUATION_CALLS
    runtime = get_evaluation_runtime()
    if evaluation_id is None:
        evaluation_id = f'call_{_EVALUATION_CALLS:03d}'
    _EVALUATION_CALLS += 1
    if empty_cache is None:
        empty_cache = bool(runtime['empty_cache'])
    started = time.perf_counter()
    cache_hits = 0
    cache_writes = 0
    metric_workers = int(runtime['metric_workers'])
    max_pending = int(runtime['max_pending_metrics']) or max(2 * metric_workers, 1)
    executor = ThreadPoolExecutor(max_workers=metric_workers) if metric_workers else None
    model.eval(); per_ds = {}; per_case = []
    for loader, name in zip(loaders, names):
        metrics = []
        pending = deque()

        def consume_metric(item):
            case_name, future = item
            case_metrics = future.result() if executor is not None else future
            metrics.append(case_metrics)
            per_case.append({
                'dataset': str(name),
                'case_id': case_name,
                **{key: float(case_metrics[key]) for key in METRIC_KEYS},
            })
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"Eval[{name}]", leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch_names = batch.get('name')
            batch_size = int(batch['image'].shape[0])
            case_names = [
                str(batch_names[index]) if batch_names is not None
                else f'batch{batch_idx:05d}_item{index:03d}'
                for index in range(batch_size)
            ]
            cache_paths = [
                _prediction_cache_path(runtime, evaluation_id, name, case_name)
                for case_name in case_names
            ]
            cached_batch = (
                bool(runtime['resume_predictions'])
                and all(path is not None and os.path.exists(path) for path in cache_paths)
            )
            if cached_batch:
                gt = batch['mask_1024']
                for index, (case_name, cache_path) in enumerate(zip(case_names, cache_paths)):
                    prediction = _load_packed_prediction(cache_path)
                    ground_truth = gt[index].squeeze().numpy().astype(np.uint8)
                    future = (
                        executor.submit(_metric_job, prediction, ground_truth)
                        if executor is not None
                        else _metric_job(prediction, ground_truth)
                    )
                    pending.append((case_name, future))
                    cache_hits += 1
                    if len(pending) >= max_pending:
                        consume_metric(pending.popleft())
                continue

            imgs = batch['image'].to(
                device,
                non_blocking=bool(runtime['non_blocking']) and device.type == 'cuda',
            )
            gt = batch["mask_1024"]
            bbs = batch['bbox'].to(
                device,
                non_blocking=bool(runtime['non_blocking']) and device.type == 'cuda',
            ).float()
            if bbs.dim() == 2:
                bbs = bbs[:, None, :]
            emb = model.image_encoder(imgs)
            se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
            low_res, _ = model.mask_decoder(
                image_embeddings=emb,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=se,
                dense_prompt_embeddings=de,
                multimask_output=False,
            )
            pred = (torch.sigmoid(F.interpolate(low_res, (1024, 1024), mode="bilinear", align_corners=False)) > 0.5)
            for i in range(imgs.shape[0]):
                batch_names = batch.get('name')
                case_name = (
                    str(batch_names[i])
                    if batch_names is not None
                    else f'batch{batch_idx:05d}_item{i:03d}'
                )
                prediction = pred[i, 0].cpu().numpy().astype(np.uint8)
                ground_truth = gt[i].squeeze().numpy().astype(np.uint8)
                cache_path = _prediction_cache_path(runtime, evaluation_id, name, case_name)
                if cache_path is not None and not os.path.exists(cache_path):
                    cache_writes += 1
                future = (
                    executor.submit(_metric_job, prediction, ground_truth, cache_path)
                    if executor is not None
                    else _metric_job(prediction, ground_truth, cache_path)
                )
                pending.append((case_name, future))
                if len(pending) >= max_pending:
                    consume_metric(pending.popleft())
            del emb, imgs, se, de, low_res, pred
            if empty_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()
        while pending:
            consume_metric(pending.popleft())
        keys = METRIC_KEYS
        per_ds[name] = {f"mean_{k}": float(np.mean([m[k] for m in metrics])) for k in keys}
    if executor is not None:
        executor.shutdown(wait=True)
    keys = METRIC_KEYS
    elapsed = time.perf_counter() - started
    return {
        "per_dataset": per_ds,
        "macro": {
            f"mean_{k}": float(np.mean([per_ds[n][f"mean_{k}"] for n in names]))
            for k in keys
        },
        'per_case': per_case,
        'evaluation_runtime': {
            'evaluation_id': evaluation_id,
            'scope': runtime['scope'],
            'sample_count': len(per_case),
            'elapsed_seconds': float(elapsed),
            'samples_per_second': float(len(per_case) / max(elapsed, 1e-12)),
            'metric_workers': metric_workers,
            'max_pending_metrics': max_pending,
            'prediction_cache_writes': cache_writes,
            'prediction_cache_hits': cache_hits,
            'empty_cache_per_batch': bool(empty_cache),
        },
    }
@torch.no_grad()
def eval_all_with_val_loss(model, loaders, names, device, max_batches=None, empty_cache=True):
    """Evaluate metrics and val loss in one encoder pass per validation batch."""
    model.eval()
    per_ds = {}
    total_loss, n_loss = 0.0, 0
    for loader, name in zip(loaders, names):
        metrics = []
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"Eval+Loss[{name}]", leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break
            imgs = batch["image"].to(device)
            gt_1024 = batch["mask_1024"]
            gt_256 = batch["mask_256"].float().to(device)
            bbs = batch["bbox"].to(device).float()
            if bbs.dim() == 2:
                bbs = bbs[:, None, :]
            B = imgs.shape[0]

            emb = model.image_encoder(imgs)
            se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
            low_res, _ = model.mask_decoder(
                image_embeddings=emb,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=se,
                dense_prompt_embeddings=de,
                multimask_output=False,
            )
            total_loss += _seg_loss_256(low_res, gt_256).item()
            n_loss += 1

            pred = (torch.sigmoid(F.interpolate(low_res, (1024, 1024), mode="bilinear", align_corners=False)) > 0.5)
            for i in range(B):
                metrics.append(compute_all_metrics(
                    pred[i, 0].cpu().numpy().astype(np.uint8),
                    gt_1024[i].squeeze().numpy().astype(np.uint8)))
            del emb, imgs, gt_256, bbs, low_res, pred, se, de
            if empty_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()
        keys = METRIC_KEYS
        per_ds[name] = {f"mean_{k}": float(np.mean([m[k] for m in metrics])) for k in keys}
    keys = METRIC_KEYS
    return {
        "per_dataset": per_ds,
        "macro": {f"mean_{k}": float(np.mean([per_ds[n][f"mean_{k}"] for n in names])) for k in keys},
        "val_loss": float(total_loss / max(n_loss, 1)),
    }


def _bnd(gt):
    k = torch.ones(1, 1, 3, 3, device=gt.device, dtype=gt.dtype)
    return (F.conv2d(gt, k, padding=1).clamp(0, 1) - (1 - F.conv2d(1 - gt, k, padding=1).clamp(0, 1))).clamp(0, 1)


def qat_recovery(model, cal_ds, device, n_steps, lr, gamma):
    _dev = next(model.parameters()).device
    model.train()
    for p in model.image_encoder.parameters(): p.requires_grad_(True)
    for p in model.prompt_encoder.parameters(): p.requires_grad_(False)
    for p in model.mask_decoder.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(model.image_encoder.parameters()), lr=lr, weight_decay=0.0)

    def compute_omega_from_mask(mask_np):
        if mask_np.sum() == 0: return 0.0
        ft = np.fft.rfft2(mask_np)
        fy = np.fft.fftfreq(mask_np.shape[0])
        fx = np.fft.rfftfreq(mask_np.shape[1])
        high = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) > 0.25
        return float((np.abs(ft) * high).sum() / (np.abs(ft).sum() + 1e-12))

    n_cal = len(cal_ds)
    omega = np.zeros(n_cal, dtype=np.float32)
    if gamma > 0:
        for i in range(n_cal):
            omega[i] = compute_omega_from_mask(cal_ds[i]["mask_256"][0].float().numpy())

    from torch.utils.checkpoint import checkpoint as ckpt_fn
    _orig_enc = model.image_encoder.forward
    def _ckpt_fwd(x):
        x = model.image_encoder.patch_embed(x)
        if model.image_encoder.pos_embed is not None: x = x + model.image_encoder.pos_embed
        for blk in model.image_encoder.blocks:
            x = ckpt_fn(blk, x, use_reentrant=False) if model.training else blk(x)
        return model.image_encoder.neck(x.permute(0, 3, 1, 2))
    model.image_encoder.forward = _ckpt_fwd

    step = 0
    while step < n_steps:
        perm = np.random.permutation(n_cal)
        for start in range(0, n_cal, 1):
            if step >= n_steps: break
            idxs = perm[start:start + 1]
            items = [cal_ds[int(i)] for i in idxs]
            imgs = torch.stack([b["image"] for b in items]).to(device)
            gt256 = torch.stack([b["mask_256"] for b in items]).float().to(device)
            bbs = torch.stack([b["bbox"] for b in items]).to(device)
            box_t = bbs[:, None, :]
            gt_hi = torch.stack([b["mask_1024"] for b in items]).float().to(device)
            if gt_hi.dim() == 2: gt_hi = gt_hi.unsqueeze(0)
            if gt_hi.dim() == 3: gt_hi = gt_hi.unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            emb = model.image_encoder(imgs)
            with torch.no_grad():
                se, de = model.prompt_encoder(points=None, boxes=box_t, masks=None)
            lr, _ = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                        sparse_prompt_embeddings=se, dense_prompt_embeddings=de, multimask_output=False)
            pred = F.interpolate(lr, (1024, 1024), mode="bilinear", align_corners=False)

            bce = F.binary_cross_entropy_with_logits(pred, gt_hi)
            ps = torch.sigmoid(pred)
            dice = 1 - (2 * (ps * gt_hi).sum((-2, -1)) / (ps.sum((-2, -1)) + gt_hi.sum((-2, -1)) + 1e-6)).mean()
            loss = 0.5 * bce + 0.5 * dice

            b = _bnd(gt_hi)
            ofs = torch.tensor([omega[int(i)] for i in idxs], dtype=torch.float32, device=device)
            lam = (1.0 * (1.0 + gamma * ofs)).view(-1, 1, 1, 1)
            loss = loss + (lam * F.binary_cross_entropy_with_logits(pred, gt_hi, weight=1 + b * 4, reduction="none")).mean()

            # Contour loss
            p_sig = torch.sigmoid(pred)
            gy = F.pad(p_sig[:,:,1:,:] - p_sig[:,:,:-1,:], (0,0,0,1))
            gx = F.pad(p_sig[:,:,:,1:] - p_sig[:,:,:,:-1], (0,1,0,0))
            grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
            loss = loss + 1.0 * F.mse_loss(grad_mag, b * 0.25)

            del emb, lr, pred, ps
            loss.backward()
            opt.step()
            step += 1

            if step % 50 == 0 or step == n_steps:
                print(f"  Step {step:4d}/{n_steps}  loss={loss.item():.4f}")
                if torch.cuda.is_available(): torch.cuda.empty_cache()

    model.image_encoder.forward = _orig_enc
    model.eval()
    return model


def full_finetune(model, train_loader, val_loaders, names, device, n_epochs, lr, patience, gamma=2.0):
    from torch.utils.checkpoint import checkpoint as ckpt_fn
    _orig = model.image_encoder.forward
    def _cf(x):
        x = model.image_encoder.patch_embed(x)
        if model.image_encoder.pos_embed is not None: x = x + model.image_encoder.pos_embed
        for blk in model.image_encoder.blocks:
            x = ckpt_fn(blk, x, use_reentrant=False) if model.training else blk(x)
        return model.image_encoder.neck(x.permute(0, 3, 1, 2))
    model.image_encoder.forward = _cf

    for p in model.image_encoder.parameters(): p.requires_grad_(True)
    for p in model.mask_decoder.parameters(): p.requires_grad_(True)
    for p in model.prompt_encoder.parameters(): p.requires_grad_(False)

    params = list(model.image_encoder.parameters()) + list(model.mask_decoder.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_epochs, eta_min=lr * 0.01)
    best_composite, best_s, pc = 0.0, None, 0

    # Precompute omega_freq from masks already in the training loop
    # Use on-the-fly computation to avoid loading all samples upfront
    def compute_omega_from_mask(mask_np):
        """Compute omega_freq for a single mask (256x256 numpy array)."""
        if mask_np.sum() == 0:
            return 0.0
        ft = np.fft.rfft2(mask_np)
        fy = np.fft.fftfreq(mask_np.shape[0])
        fx = np.fft.rfftfreq(mask_np.shape[1])
        high = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) > 0.25
        return float((np.abs(ft) * high).sum() / (np.abs(ft).sum() + 1e-12))

    for ep in range(n_epochs):
        model.train()
        el, nb = 0.0, 0
        for idx, batch in enumerate(tqdm(train_loader, desc=f"FT{ep+1}", leave=False)):
            imgs = batch["image"].to(device)
            gt = batch["mask_1024"].to(device).float()
            if gt.dim() == 2: gt = gt.unsqueeze(0)
            if gt.dim() == 3: gt = gt.unsqueeze(1)
            bbs = batch["bbox"].to(device).float()
            if bbs.dim() == 2: bbs = bbs[:, None, :]

            # Compute omega on-the-fly from mask_256
            mask256_batch = batch["mask_256"]
            ofs_vals = [compute_omega_from_mask(mask256_batch[i][0].numpy()) for i in range(imgs.shape[0])]
            ofs = torch.tensor(ofs_vals, dtype=torch.float32, device=device)

            opt.zero_grad(set_to_none=True)
            emb = model.image_encoder(imgs)
            with torch.no_grad():
                se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
            lr, _ = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                        sparse_prompt_embeddings=se, dense_prompt_embeddings=de, multimask_output=False)
            pred = F.interpolate(lr, (1024,1024), mode="bilinear", align_corners=False)

            bce = F.binary_cross_entropy_with_logits(pred, gt)
            ps = torch.sigmoid(pred)
            dice = 1 - (2*(ps*gt).sum((-2,-1)) / (ps.sum((-2,-1)) + gt.sum((-2,-1)) + 1e-6)).mean()
            loss = 0.5*bce + 0.5*dice

            k = torch.ones(1,1,3,3,device=gt.device)
            bnd = (F.conv2d(gt,k,padding=1).clamp(0,1) - (1-F.conv2d(1-gt,k,padding=1).clamp(0,1))).clamp(0,1)
            lam = (2.0 * (1.0 + gamma * ofs)).view(-1, 1, 1, 1)
            loss = loss + (lam * F.binary_cross_entropy_with_logits(pred, gt, weight=1+bnd*4, reduction="none")).mean()

            p_sig = torch.sigmoid(pred)
            gy = F.pad(p_sig[:,:,1:,:] - p_sig[:,:,:-1,:], (0,0,0,1))
            gx = F.pad(p_sig[:,:,:,1:] - p_sig[:,:,:,:-1], (0,1,0,0))
            grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
            loss = loss + 1.0 * F.mse_loss(grad_mag, bnd * 0.25)

            del emb, lr, pred, ps
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            el += loss.item()
            nb += 1

        sch.step()
        avg_loss = el / max(nb, 1)

        fv = eval_all(model, val_loaders, names, device)["macro"]
        hd95_norm = max(0.0, 1.0 - fv['mean_hd95'] / 20.0)
        composite = fv['mean_dice'] + fv['mean_boundary_f1'] + hd95_norm

        print(f"  Epoch {ep+1:02d}/{n_epochs}  loss={avg_loss:.4f}  "
              f"Dice={fv['mean_dice']:.4f} BF1={fv['mean_boundary_f1']:.4f} HD95={fv['mean_hd95']:.1f}")

        if composite > best_composite:
            best_composite = composite
            pc = 0
            best_s = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"    ↑ best composite={best_composite:.4f}")
        else:
            pc += 1
            if pc >= patience:
                print(f"  Early stop at epoch {ep+1}")
                break

    if best_s:
        model.load_state_dict(best_s)
        model.to(device)
    model.image_encoder.forward = _orig
    model.eval()
    return model


def _dice_loss_logits(pred, target):
    p = torch.sigmoid(pred)
    num = (p * target).sum(dim=(-2, -1))
    denom = p.pow(2).sum(dim=(-2, -1)) + target.pow(2).sum(dim=(-2, -1)) + 1e-6
    return (1.0 - 2.0 * num / denom).mean()


def _seg_loss_256(low_res, gt_256):
    return _dice_loss_logits(low_res, gt_256) + F.binary_cross_entropy_with_logits(low_res, gt_256)


@torch.no_grad()
def compute_val_loss_fair(model, val_loaders, device, max_batches=None):
    model.eval()
    total, n = 0.0, 0
    for loader in val_loaders:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            imgs = batch["image"].to(device)
            gt_256 = batch["mask_256"].float().to(device)
            bbs = batch["bbox"].to(device).float()
            if bbs.dim() == 2:
                bbs = bbs[:, None, :]
            emb = model.image_encoder(imgs)
            se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
            low_res, _ = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                            sparse_prompt_embeddings=se, dense_prompt_embeddings=de,
                                            multimask_output=False)
            total += _seg_loss_256(low_res, gt_256).item()
            n += 1
    return total / max(n, 1)


@torch.no_grad()
def compute_probe_loss(model, loader, device, max_batches=None):
    model.eval()
    total, n = 0.0, 0
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        imgs = batch["image"].to(device)
        gt_256 = batch["mask_256"].float().to(device)
        bbs = batch["bbox"].to(device).float()
        if bbs.dim() == 2:
            bbs = bbs[:, None, :]
        emb = model.image_encoder(imgs)
        se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
        low_res, _ = model.mask_decoder(
            image_embeddings=emb,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=se,
            dense_prompt_embeddings=de,
            multimask_output=False,
        )
        total += _seg_loss_256(low_res, gt_256).item()
        n += 1
    return total / max(n, 1)


def _quantize_linear_inplace(linear, bit):
    saved = (linear.weight.data.clone(), linear.bias.data.clone() if linear.bias is not None else None)
    w_q = fake_quantize_per_channel(linear.weight.data.float().cpu().numpy(), bit)
    linear.weight.data.copy_(torch.from_numpy(w_q).to(linear.weight.device, dtype=linear.weight.dtype))
    if linear.bias is not None:
        b_q = fake_quantize_per_tensor(linear.bias.data.float().cpu().numpy(), bit)
        linear.bias.data.copy_(torch.from_numpy(b_q).to(linear.bias.device, dtype=linear.bias.dtype))
    return saved


def _restore_linear(linear, saved):
    weight, bias = saved
    linear.weight.data.copy_(weight)
    if linear.bias is not None and bias is not None:
        linear.bias.data.copy_(bias)


def _make_quantlinear_like(
    linear, weight_bit, activation_bit=None, activation_threshold=None,
):
    """Algorithm 1, line 4. Use the final per-tensor Brevitas operators.

    Copy the FP32 parameters before forwarding the calibration images.
    Only the candidate weight bit varies in ContourMPQ. The deployment
    activation bit stays at three in both the probe and replace_encoder.
    """
    import brevitas.nn as qnn
    import brevitas.quant as quant
    if activation_bit is None:
        activation_bit = weight_bit
    q = qnn.QuantLinear(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        weight_quant=quant.Int8WeightPerTensorFloat,
        input_quant=quant.Int8ActPerTensorFloat,
        weight_bit_width=int(weight_bit),
        input_bit_width=int(activation_bit),
        return_quant_tensor=False,
    ).to(linear.weight.device)
    with torch.no_grad():
        q.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            q.bias.data.copy_(linear.bias.data)
    if activation_threshold is not None:
        set_quantlinear_activation_threshold(q, activation_threshold)
    return q


def _swap_block_group_with_quant(
    block, group, bit, activation_bit=None,
    activation_thresholds=None, block_index=None,
):
    # Algorithm 1, lines 2-4 and Appendix D, Quantization and prompts.
    # Replace both projections of exactly one group. Keep the original
    # modules so line 6 restores object identity as well as parameters.
    if group == "attn":
        pairs = [(block.attn, "qkv"), (block.attn, "proj")]
    elif group == "mlp":
        pairs = [(block.mlp, "lin1"), (block.mlp, "lin2")]
    else:
        raise ValueError(f"Unsupported block group: {group}")
    swapped = []
    for parent, attr in pairs:
        old = getattr(parent, attr)
        threshold = None
        if activation_thresholds is not None:
            if block_index is None:
                raise ValueError("block_index is required with activation thresholds")
            threshold = activation_thresholds[
                f"blocks.{block_index}.{group}.{attr}"
            ]
        setattr(
            parent,
            attr,
            _make_quantlinear_like(old, bit, activation_bit, threshold),
        )
        swapped.append((parent, attr, old))
    return swapped


def _restore_swapped_modules(swapped):
    for parent, attr, old in swapped:
        setattr(parent, attr, old)


def _verify_probe_restoration(
    swapped,
    *,
    mode,
    block_index,
    group,
    weight_bit,
):
    """Verify and describe one temporary QuantLinear probe restoration.

    Restoring the exact original module objects proves that the temporary
    QuantLinear objects cannot remain installed.  A full image-encoder digest
    is checked once before and once after the complete probe sweep; hashing the
    85M-parameter encoder for every candidate would add hundreds of redundant
    device-to-host copies without strengthening the identity check.
    """
    modules_restored = all(
        getattr(parent, attr) is old for parent, attr, old in swapped
    )
    record = {
        "probe_id": (
            f"{mode}:block{int(block_index):02d}:{group}:w{int(weight_bit)}"
        ),
        "mode": str(mode),
        "block_index": int(block_index),
        "group": str(group),
        "weight_bit": int(weight_bit),
        "module_identity_restored": bool(modules_restored),
        "covered_by_final_model_hash": True,
    }
    if not modules_restored:
        raise RuntimeError(
            f"Temporary QuantLinear module identity was not restored for "
            f"{record['probe_id']}"
        )
    return record


def _probe_integrity_metadata(mode, initial_hash, final_hash, records):
    expected_unique = len({record["probe_id"] for record in records})
    final_hash_restored = final_hash == initial_hash
    all_verified = (
        bool(records)
        and expected_unique == len(records)
        and final_hash_restored
        and all(record["module_identity_restored"] for record in records)
    )
    return {
        "mode": str(mode),
        "model_hash_before": initial_hash,
        "model_hash_after": final_hash,
        "model_hash_restored": bool(final_hash_restored),
        "restore_checks": int(len(records)),
        "unique_probe_ids": int(expected_unique),
        "all_probes_verified": bool(all_verified),
        "probes": records,
    }


def _swap_linear_unit_with_quant(
    block, unit_name, bit, activation_bit=None,
    activation_thresholds=None, block_index=None,
):
    if unit_name in {"qkv", "proj"}:
        parent = block.attn
    elif unit_name in {"lin1", "lin2"}:
        parent = block.mlp
    else:
        raise ValueError(f"Unsupported linear unit: {unit_name}")
    old = getattr(parent, unit_name)
    threshold = None
    if activation_thresholds is not None:
        if block_index is None:
            raise ValueError("block_index is required with activation thresholds")
        group = "attn" if unit_name in {"qkv", "proj"} else "mlp"
        threshold = activation_thresholds[
            f"blocks.{block_index}.{group}.{unit_name}"
        ]
    setattr(
        parent,
        unit_name,
        _make_quantlinear_like(old, bit, activation_bit, threshold),
    )
    return [(parent, unit_name, old)]


def _as_nchw(tensor, name):
    if not torch.is_tensor(tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim == 2:
        tensor = tensor[None, None]
    elif tensor.ndim == 3:
        tensor = tensor[:, None]
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"{name} must have shape [B,1,H,W], got {tuple(tensor.shape)}")
    return tensor


def build_pseudo_boundary_band(fp32_logits, radius=2):
    """Algorithm 1, line 1. Build the support of Eq. (5) on decoder logits.

    Threshold at zero, replicate the edges and use a square (2r+1) window.
    A max pool gives dilation and a negated max pool gives erosion.
    Their difference selects the two-sided band on the 256 x 256 grid.
    """
    logits = _as_nchw(fp32_logits, "fp32_logits")
    radius = int(radius)
    if radius < 0:
        raise ValueError("boundary radius must be non-negative")
    pseudo_mask = (logits >= 0).to(dtype=logits.dtype)
    if radius == 0:
        return torch.zeros_like(pseudo_mask, dtype=torch.bool)
    kernel = 2 * radius + 1
    padded = F.pad(
        pseudo_mask, (radius, radius, radius, radius), mode="replicate"
    )
    dilation = F.max_pool2d(padded, kernel_size=kernel, stride=1)
    erosion = -F.max_pool2d(-padded, kernel_size=kernel, stride=1)
    return (dilation >= 0.5) ^ (erosion >= 0.5)


def _build_gt_boundary_band(gt_mask, radius=2):
    mask = _as_nchw(gt_mask, "gt_mask").float()
    radius = int(radius)
    if radius < 0:
        raise ValueError("boundary radius must be non-negative")
    if radius == 0:
        return torch.zeros_like(mask, dtype=torch.bool)
    kernel = 2 * radius + 1
    binary = (mask >= 0.5).to(mask.dtype)
    padded = F.pad(binary, (radius, radius, radius, radius), mode="replicate")
    dilation = F.max_pool2d(padded, kernel_size=kernel, stride=1)
    erosion = -F.max_pool2d(-padded, kernel_size=kernel, stride=1)
    return (dilation >= 0.5) ^ (erosion >= 0.5)


def sobel_logit_slope(fp32_logits):
    """Normalized Sobel magnitude using /8 kernels and replicate padding."""
    logits = _as_nchw(fp32_logits, "fp32_logits")
    dtype = logits.dtype if logits.is_floating_point() else torch.float32
    logits = logits.to(dtype=dtype)
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=logits.device,
        dtype=dtype,
    ).view(1, 1, 3, 3) / 8.0
    kernel_y = kernel_x.transpose(-1, -2)
    padded = F.pad(logits, (1, 1, 1, 1), mode="replicate")
    grad_x = F.conv2d(padded, kernel_x)
    grad_y = F.conv2d(padded, kernel_y)
    return torch.sqrt(grad_x.square() + grad_y.square())


def per_image_slope_floor(
    slope, band, quantile=0.05, minimum=1e-6, return_valid=False
):
    """Return max(q_positive_boundary_slope, minimum) independently per image."""
    slope = _as_nchw(slope, "slope")
    band = _as_nchw(band, "band").bool()
    if slope.shape != band.shape:
        raise ValueError("slope and band must have identical shapes")
    quantile = float(quantile)
    minimum = float(minimum)
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("slope floor quantile must be in [0, 1]")
    if minimum <= 0.0:
        raise ValueError("slope minimum must be positive")
    floors = []
    valid = []
    for sample_slope, sample_band in zip(slope, band):
        values = sample_slope[sample_band]
        values = values[torch.isfinite(values) & (values > 0)]
        has_positive = values.numel() > 0
        floor = (
            torch.quantile(values.float(), quantile).to(slope.dtype)
            if has_positive
            else slope.new_tensor(minimum)
        )
        floors.append(torch.maximum(floor, slope.new_tensor(minimum)))
        valid.append(has_positive)
    floor_tensor = torch.stack(floors)
    if return_valid:
        return floor_tensor, torch.tensor(valid, device=slope.device, dtype=torch.bool)
    return floor_tensor


def _boundary_only_cost(fp32_logits, quant_logits, band, return_details=False):
    """Algorithm 1, line 5, Eq. (5). Average squared logit error per image.

    Normalizing each band independently gives small and large objects
    equal weight. If the band is empty, use the whole grid for that image.
    The probe loop takes the outer mean over the calibration set.
    """
    fp32_logits = _as_nchw(fp32_logits, "fp32_logits")
    quant_logits = _as_nchw(quant_logits, "quant_logits")
    band = _as_nchw(band, "band").bool()
    if fp32_logits.shape != quant_logits.shape or fp32_logits.shape != band.shape:
        raise ValueError("fp32_logits, quant_logits, and band must have identical shapes")
    squared_error = (quant_logits - fp32_logits).square()
    values = []
    empty_count = 0
    for sample_error, sample_band in zip(squared_error, band):
        if sample_band.any().item():
            values.append(sample_error[sample_band].mean())
        else:
            values.append(sample_error.mean())
            empty_count += 1
    per_image = torch.stack(values)
    result = per_image.mean()
    if return_details:
        return result, {
            "per_image": per_image,
            "fallback_count": int(empty_count),
            "empty_band_count": int(empty_count),
            "no_positive_slope_count": 0,
        }
    return result


def displacement_cost(
    fp32_logits,
    quant_logits,
    slope,
    band,
    floor,
    return_details=False,
):
    """Mean per-image squared normal displacement over boundary pixels.

    The denominator is the boundary-pixel count, never the inverse-slope weight
    sum. Empty bands use global logit MSE; bands without positive finite slopes
    use ordinary boundary-only MSE. Both paths are counted and no case is dropped.
    """
    fp32_logits = _as_nchw(fp32_logits, "fp32_logits")
    quant_logits = _as_nchw(quant_logits, "quant_logits")
    slope = _as_nchw(slope, "slope")
    band = _as_nchw(band, "band").bool()
    if not (
        fp32_logits.shape == quant_logits.shape == slope.shape == band.shape
    ):
        raise ValueError("logits, slope, and band must have identical shapes")
    floor = torch.as_tensor(floor, device=slope.device, dtype=slope.dtype).reshape(-1)
    if floor.numel() == 1:
        floor = floor.repeat(slope.shape[0])
    if floor.numel() != slope.shape[0]:
        raise ValueError("floor must be scalar or contain one value per image")

    squared_error = (quant_logits - fp32_logits).square()
    values = []
    empty_band_count = 0
    no_positive_slope_count = 0
    for index, (sample_error, sample_slope, sample_band) in enumerate(
        zip(squared_error, slope, band)
    ):
        if not sample_band.any().item():
            values.append(sample_error.mean())
            empty_band_count += 1
            continue
        boundary_slope = sample_slope[sample_band]
        positive = torch.isfinite(boundary_slope) & (boundary_slope > 0)
        if not positive.any().item():
            values.append(sample_error[sample_band].mean())
            no_positive_slope_count += 1
            continue
        denominator = torch.maximum(
            boundary_slope, floor[index].clamp_min(torch.finfo(slope.dtype).tiny)
        )
        values.append((sample_error[sample_band] / denominator.square()).mean())
    per_image = torch.stack(values)
    result = per_image.mean()
    if return_details:
        return result, {
            "per_image": per_image,
            "fallback_count": int(empty_band_count + no_positive_slope_count),
            "empty_band_count": int(empty_band_count),
            "no_positive_slope_count": int(no_positive_slope_count),
        }
    return result


def _probe_objective_cost(
    fp32_logits, quant_logits, band, slope, floor, mode, return_details=False
):
    if mode == "output_mse_probe":
        fp32_logits = _as_nchw(fp32_logits, "fp32_logits")
        quant_logits = _as_nchw(quant_logits, "quant_logits")
        per_image = (quant_logits - fp32_logits).square().flatten(1).mean(1)
        result = per_image.mean()
        if return_details:
            return result, {
                "per_image": per_image,
                "fallback_count": 0,
                "empty_band_count": 0,
                "no_positive_slope_count": 0,
            }
        return result
    if mode == "boundary_only_probe":
        return _boundary_only_cost(
            fp32_logits, quant_logits, band, return_details=return_details
        )
    if mode == "bl_displacement_probe":
        return displacement_cost(
            fp32_logits,
            quant_logits,
            slope,
            band,
            floor,
            return_details=return_details,
        )
    raise ValueError(f"Unsupported displacement probe mode: {mode}")


def _module_state_digest(module):
    digest = hashlib.sha256()
    for name, submodule in module.named_modules():
        digest.update(name.encode("utf-8"))
        digest.update(type(submodule).__module__.encode("utf-8"))
        digest.update(type(submodule).__qualname__.encode("utf-8"))
    for name, tensor in module.state_dict().items():
        value = tensor.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _probe_cache_digest(records):
    digest = hashlib.sha256()
    for record in records:
        for key in ("images", "boxes", "fp32_logits", "band", "slope", "floor"):
            value = record[key].detach().contiguous().cpu()
            digest.update(key.encode("ascii"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def collect_displacement_probe_cache(
    model,
    loader,
    device,
    max_batches=32,
    boundary_source="pseudo",
    boundary_band_radius=2,
    slope_floor_quantile=0.05,
    slope_operator="sobel",
    slope_min=1e-6,
):
    # Algorithm 1, line 1. Use the unmodified prompted decoder once per
    # image. All candidates share the cached images, boxes, logits and
    # spatial support. Only the inverse-slope comparator uses the slope.
    if boundary_source not in {"pseudo", "gt"}:
        raise ValueError("boundary_source must be pseudo or gt")
    if slope_operator != "sobel":
        raise ValueError("Only normalized Sobel slope is supported")
    model.eval()
    records = []
    empty_band_count = 0
    no_positive_slope_count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = batch["image"].to(device)
        boxes = batch["bbox"].to(device).float()
        if boxes.dim() == 2:
            boxes = boxes[:, None, :]
        embeddings = model.image_encoder(images)
        sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
        fp32_logits, _ = model.mask_decoder(
            image_embeddings=embeddings,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        if boundary_source == "pseudo":
            band = build_pseudo_boundary_band(fp32_logits, boundary_band_radius)
        else:
            if "mask_256" in batch:
                gt_mask = batch["mask_256"]
            elif "mask" in batch:
                gt_mask = batch["mask"]
            else:
                raise KeyError("GT boundary source requires mask_256 or mask")
            gt_mask = _as_nchw(gt_mask.to(device), "gt_mask").float()
            if gt_mask.shape[-2:] != fp32_logits.shape[-2:]:
                gt_mask = F.interpolate(
                    gt_mask, size=fp32_logits.shape[-2:], mode="nearest"
                )
            band = _build_gt_boundary_band(gt_mask, boundary_band_radius)
        slope = sobel_logit_slope(fp32_logits)
        floor, valid_positive = per_image_slope_floor(
            slope,
            band,
            quantile=slope_floor_quantile,
            minimum=slope_min,
            return_valid=True,
        )
        per_image_band = band.flatten(1).any(1)
        empty_band_count += int((~per_image_band).sum().item())
        no_positive_slope_count += int((per_image_band & ~valid_positive).sum().item())
        records.append(
            {
                "images": images.detach().cpu(),
                "boxes": boxes.detach().cpu(),
                "fp32_logits": fp32_logits.detach().cpu(),
                "band": band.detach().cpu(),
                "slope": slope.detach().cpu(),
                "floor": floor.detach().cpu(),
            }
        )
        del images, boxes, embeddings, sparse, dense, fp32_logits, band, slope, floor
    return {
        "records": records,
        "digest": _probe_cache_digest(records),
        "image_count": int(sum(record["images"].shape[0] for record in records)),
        "batch_count": int(len(records)),
        "empty_band_count": int(empty_band_count),
        "no_positive_slope_count": int(no_positive_slope_count),
        "empty_boundary_fallback_count": int(
            empty_band_count + no_positive_slope_count
        ),
        "boundary_source": boundary_source,
        "boundary_band_radius": int(boundary_band_radius),
        "slope_operator": "sobel_normalized_by_8_replicate_padding",
        "slope_floor_quantile": float(slope_floor_quantile),
        "slope_min": float(slope_min),
    }


@torch.no_grad()
def _compute_displacement_probe_values(model, cache, device, mode):
    model.eval()
    values = []
    fallback_count = 0
    for record in cache["records"]:
        images = record["images"].to(device)
        boxes = record["boxes"].to(device)
        fp32_logits = record["fp32_logits"].to(device)
        band = record["band"].to(device)
        slope = record["slope"].to(device)
        floor = record["floor"].to(device)
        embeddings = model.image_encoder(images)
        sparse, dense = model.prompt_encoder(points=None, boxes=boxes, masks=None)
        quant_logits, _ = model.mask_decoder(
            image_embeddings=embeddings,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        _, details = _probe_objective_cost(
            fp32_logits,
            quant_logits,
            band,
            slope,
            floor,
            mode,
            return_details=True,
        )
        values.extend(float(value) for value in details["per_image"].detach().cpu())
        fallback_count += int(details["fallback_count"])
        del images, boxes, fp32_logits, band, slope, floor
        del embeddings, sparse, dense, quant_logits
    return values, fallback_count


def compute_block_displacement_costs(
    model,
    loader,
    device,
    bit_options,
    mode,
    max_batches=32,
    num_blocks=12,
    boundary_source="pseudo",
    boundary_band_radius=2,
    slope_floor_quantile=0.05,
    slope_operator="sobel",
    slope_min=1e-6,
    empty_boundary_fallback="boundary_only",
    activation_bit=3,
    activation_thresholds=None,
    return_metadata=False,
):
    """Evaluate all 24 block groups with deployment-matched temporary QuantLinear."""
    if mode not in {
        "output_mse_probe",
        "boundary_only_probe",
        "bl_displacement_probe",
    }:
        raise ValueError(f"Unsupported displacement cost mode: {mode}")
    if int(activation_bit) != 3:
        raise ValueError("Boundary-displacement candidate activation bit is locked to 3")
    if empty_boundary_fallback != "boundary_only":
        raise ValueError("empty_boundary_fallback is locked to boundary_only")
    bit_options = sorted(int(bit) for bit in bit_options)
    cache = collect_displacement_probe_cache(
        model,
        loader,
        device,
        max_batches=max_batches,
        boundary_source=boundary_source,
        boundary_band_radius=boundary_band_radius,
        slope_floor_quantile=slope_floor_quantile,
        slope_operator=slope_operator,
        slope_min=slope_min,
    )
    attn_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    mlp_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    initial_hash = _module_state_digest(model.image_encoder)
    probe_restore_records = []
    candidate_fallback_count = 0

    # Algorithm 1, lines 2-7. Interleave attention and MLP within a bit.
    # Each trial starts from FP32, so loop order does not mix group errors.
    for block_index in range(num_blocks):
        block = model.image_encoder.blocks[block_index]
        for bit_index, weight_bit in enumerate(bit_options):
            for group, destination in (("attn", attn_costs), ("mlp", mlp_costs)):
                swapped = _swap_block_group_with_quant(
                    block,
                    group,
                    weight_bit,
                    activation_bit=3,
                    activation_thresholds=activation_thresholds,
                    block_index=block_index,
                )
                try:
                    values, fallback_count = _compute_displacement_probe_values(
                        model, cache, device, mode
                    )
                    # Eq. (5), outer average over the cached Cal32 images.
                    destination[block_index, bit_index] = max(
                        0.0, float(np.mean(values) if values else 0.0)
                    )
                    candidate_fallback_count += int(fallback_count)
                finally:
                    # Algorithm 1, line 6. Restore even if decoding raises.
                    _restore_swapped_modules(swapped)
                    probe_restore_records.append(
                        _verify_probe_restoration(
                            swapped,
                            mode=mode,
                            block_index=block_index,
                            group=group,
                            weight_bit=weight_bit,
                        )
                    )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(
            f"  {mode} block {block_index:02d}: "
            f"attn={attn_costs[block_index].tolist()} "
            f"mlp={mlp_costs[block_index].tolist()}"
        )

    final_hash = _module_state_digest(model.image_encoder)
    if final_hash != initial_hash:
        raise RuntimeError("Model state hash changed after temporary QuantLinear probing")
    probe_integrity = _probe_integrity_metadata(
        mode, initial_hash, final_hash, probe_restore_records
    )
    metadata = {
        "importance_objective": displacement_importance_objective(mode),
        "importance_uses_gt_mask": bool(boundary_source == "gt"),
        "importance_uses_gt_bbox": True,
        "boundary_source": (
            "fp32_pseudo_mask" if boundary_source == "pseudo" else "gt_mask_oracle"
        ),
        "boundary_band_radius": int(boundary_band_radius),
        "slope_operator": "sobel_normalized_by_8_replicate_padding",
        "slope_floor_quantile": float(slope_floor_quantile),
        "slope_min": float(slope_min),
        "normalization": "per_image_boundary_pixel_count",
        "empty_boundary_fallback": empty_boundary_fallback,
        "empty_boundary_fallback_count": int(
            cache["empty_boundary_fallback_count"]
        ),
        "candidate_fallback_evaluations": int(candidate_fallback_count),
        "probe_backend": "temporary_brevitas_quantlinear",
        "probe_activation_bit": 3,
        "cache_digest": cache["digest"],
        "cache_image_count": cache["image_count"],
        "cache_batch_count": cache["batch_count"],
        "restore_checks": int(len(probe_restore_records)),
        "model_hash_before": initial_hash,
        "model_hash_after": final_hash,
        "model_hash_restored": True,
        "probe_integrity": probe_integrity,
    }
    if return_metadata:
        return attn_costs, mlp_costs, metadata
    return attn_costs, mlp_costs


@torch.no_grad()
def _collect_bl_output_probe_cache(
    model, loader, device, max_batches=None,
    boundary_weight=4.0, mask_weight=0.25, threshold=0.5):
    """Cache unlabeled FP32 logits and pseudo-boundary Fisher weights."""
    model.eval()
    cache = []
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        imgs = batch["image"].to(device)
        bbs = batch["bbox"].to(device).float()
        if bbs.dim() == 2:
            bbs = bbs[:, None, :]
        emb = model.image_encoder(imgs)
        se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
        low_res, _ = model.mask_decoder(
            image_embeddings=emb,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=se,
            dense_prompt_embeddings=de,
            multimask_output=False,
        )
        prob = torch.sigmoid(low_res).detach()
        pseudo_mask = (prob > float(threshold)).float()
        pseudo_boundary = _bnd(pseudo_mask).detach()
        curvature = (prob * (1.0 - prob)).detach()
        weight = curvature * (1.0 + float(mask_weight) * pseudo_mask + float(boundary_weight) * pseudo_boundary)
        cache.append((imgs.detach().cpu(), bbs.detach().cpu(), low_res.detach().cpu(), weight.detach().cpu()))
        del imgs, bbs, emb, se, de, low_res, prob, pseudo_mask, pseudo_boundary, curvature, weight
    return cache


def _aggregate_probe_values(
    values, aggregation="mean", trim_q=0.1, aggregation_groups=1
):
    """Aggregate per-batch probe losses with optional outlier robustness."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if aggregation == "mean":
        return float(arr.mean())
    if aggregation == "median":
        return float(np.median(arr))
    if aggregation == "domain_median_mean":
        group_count = int(aggregation_groups)
        if group_count <= 0:
            raise ValueError("aggregation_groups must be positive")
        grouped_medians = [
            float(np.median(arr[group_index::group_count]))
            for group_index in range(min(group_count, arr.size))
            if arr[group_index::group_count].size > 0
        ]
        return float(np.mean(grouped_medians))

    q = float(trim_q)
    if not 0.0 <= q < 0.5:
        raise ValueError("trim_q must be in [0, 0.5)")
    if arr.size < 3 or q <= 0.0:
        return float(arr.mean())

    lo = float(np.quantile(arr, q))
    hi = float(np.quantile(arr, 1.0 - q))
    if aggregation == "winsor_mean":
        return float(np.clip(arr, lo, hi).mean())
    if aggregation == "trimmed_mean":
        kept = arr[(arr >= lo) & (arr <= hi)]
        if kept.size == 0:
            return float(arr.mean())
        return float(kept.mean())
    raise ValueError(f"Unknown output probe aggregation: {aggregation}")


def _boundary_tail_disagreement(
    base_logits,
    candidate_logits,
    threshold=0.5,
    quantile=0.95,
):
    """Return tail logit error on the union of teacher/student boundaries."""
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    if base_logits.shape != candidate_logits.shape:
        raise ValueError("base and candidate logits must have the same shape")

    base_mask = (torch.sigmoid(base_logits) > float(threshold)).float()
    candidate_mask = (
        torch.sigmoid(candidate_logits) > float(threshold)
    ).float()
    boundary_union = (
        (_bnd(base_mask) + _bnd(candidate_mask)) > 0
    )
    squared_error = (candidate_logits - base_logits).pow(2)
    per_sample = []
    for sample_error, sample_boundary in zip(
        squared_error,
        boundary_union,
    ):
        values = sample_error[sample_boundary]
        if values.numel() == 0:
            values = sample_error.reshape(-1)
        per_sample.append(torch.quantile(values.float(), q))
    if not per_sample:
        return 0.0
    return float(torch.stack(per_sample).mean().item())


@torch.no_grad()
def _compute_bl_output_probe_values(
    model, cache, device,
    tail_boundary_weight=0.0, tail_boundary_quantile=0.95, threshold=0.5,
):
    model.eval()
    per_batch = []
    for imgs_cpu, bbs_cpu, base_cpu, weight_cpu in cache:
        imgs = imgs_cpu.to(device)
        bbs = bbs_cpu.to(device)
        base = base_cpu.to(device)
        weight = weight_cpu.to(device)
        emb = model.image_encoder(imgs)
        se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
        low_res, _ = model.mask_decoder(
            image_embeddings=emb,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=se,
            dense_prompt_embeddings=de,
            multimask_output=False,
        )
        denom = weight.sum().clamp_min(1e-6)
        cost = ((low_res - base).pow(2) * weight).sum().div(denom).item()
        if float(tail_boundary_weight) > 0.0:
            cost += float(tail_boundary_weight) * _boundary_tail_disagreement(
                base,
                low_res,
                threshold=threshold,
                quantile=tail_boundary_quantile,
            )
        per_batch.append(cost)
        del imgs, bbs, base, weight, emb, se, de, low_res
    return per_batch


@torch.no_grad()
def _compute_bl_output_probe_cost(
    model, cache, device, aggregation="mean", trim_q=0.1,
    tail_boundary_weight=0.0, tail_boundary_quantile=0.95, threshold=0.5,
    aggregation_groups=1,
):
    per_batch = _compute_bl_output_probe_values(
        model,
        cache,
        device,
        tail_boundary_weight=tail_boundary_weight,
        tail_boundary_quantile=tail_boundary_quantile,
        threshold=threshold,
    )
    return _aggregate_probe_values(
        per_batch,
        aggregation=aggregation,
        trim_q=trim_q,
        aggregation_groups=aggregation_groups,
    )


def compute_block_bl_output_probe_costs(
    model, loader, device, bit_options, max_batches=16, num_blocks=12,
    boundary_weight=4.0, mask_weight=0.25, threshold=0.5,
    aggregation="mean", trim_q=0.1, activation_bit=None,
    tail_boundary_weight=0.0, tail_boundary_quantile=0.95,
    aggregation_groups=1, activation_thresholds=None,
    return_metadata=False):
    """Mask-free, GT-box-prompted output perturbation under QuantLinear swaps."""
    bit_options = sorted(bit_options)
    attn_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    mlp_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    cache = _collect_bl_output_probe_cache(
        model, loader, device, max_batches=max_batches,
        boundary_weight=boundary_weight, mask_weight=mask_weight, threshold=threshold)
    initial_hash = _module_state_digest(model.image_encoder)
    probe_restore_records = []
    print(
        f"  BL-output-probe cache: batches={len(cache)}, boundary_weight={boundary_weight}, "
        f"mask_weight={mask_weight}, threshold={threshold}, aggregation={aggregation}, "
        f"trim_q={trim_q}, tail_weight={tail_boundary_weight}, "
        f"tail_quantile={tail_boundary_quantile}"
    )

    for l in range(num_blocks):
        block = model.image_encoder.blocks[l]
        for bit_idx, bw in enumerate(bit_options):
            swapped = _swap_block_group_with_quant(
                block, "attn", bw, activation_bit,
                activation_thresholds=activation_thresholds, block_index=l,
            )
            try:
                attn_costs[l, bit_idx] = max(0.0, float(_compute_bl_output_probe_cost(
                    model, cache, device, aggregation=aggregation, trim_q=trim_q,
                    tail_boundary_weight=tail_boundary_weight,
                    tail_boundary_quantile=tail_boundary_quantile,
                    threshold=threshold,
                    aggregation_groups=aggregation_groups)))
            finally:
                _restore_swapped_modules(swapped)
                probe_restore_records.append(
                    _verify_probe_restoration(
                        swapped,
                        mode="bl_output_probe",
                        block_index=l,
                        group="attn",
                        weight_bit=bw,
                    )
                )

            swapped = _swap_block_group_with_quant(
                block, "mlp", bw, activation_bit,
                activation_thresholds=activation_thresholds, block_index=l,
            )
            try:
                mlp_costs[l, bit_idx] = max(0.0, float(_compute_bl_output_probe_cost(
                    model, cache, device, aggregation=aggregation, trim_q=trim_q,
                    tail_boundary_weight=tail_boundary_weight,
                    tail_boundary_quantile=tail_boundary_quantile,
                    threshold=threshold,
                    aggregation_groups=aggregation_groups)))
            finally:
                _restore_swapped_modules(swapped)
                probe_restore_records.append(
                    _verify_probe_restoration(
                        swapped,
                        mode="bl_output_probe",
                        block_index=l,
                        group="mlp",
                        weight_bit=bw,
                    )
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"  BL-output-probe block {l:02d}: attn={attn_costs[l].tolist()} mlp={mlp_costs[l].tolist()}")

    final_hash = _module_state_digest(model.image_encoder)
    if final_hash != initial_hash:
        raise RuntimeError(
            "Model state hash changed after temporary BL-output probing"
        )
    metadata = {
        "cache_batch_count": int(len(cache)),
        "probe_integrity": _probe_integrity_metadata(
            "bl_output_probe", initial_hash, final_hash, probe_restore_records
        ),
    }
    if return_metadata:
        return attn_costs, mlp_costs, metadata
    return attn_costs, mlp_costs


def _bit_map_key(attn_bits, mlp_bits):
    return tuple(int(bit) for bit in attn_bits) + tuple(int(bit) for bit in mlp_bits)


def _aggregate_indexed_probe_values(
    values, indices, aggregation, trim_q, aggregation_groups,
):
    subset = [values[index] for index in indices]
    if aggregation != "domain_median_mean":
        return _aggregate_probe_values(
            subset,
            aggregation=aggregation,
            trim_q=trim_q,
            aggregation_groups=aggregation_groups,
        )

    grouped = [[] for _ in range(aggregation_groups)]
    for index in indices:
        grouped[index % aggregation_groups].append(values[index])
    medians = [float(np.median(group)) for group in grouped if group]
    return float(np.mean(medians)) if medians else 0.0


@torch.no_grad()
def compute_block_bl_output_probe_kfold_costs(
    model, loader, device, bit_options, target_avg_bits, total_batches=32,
    cv_folds=4,
    candidate_aggregations=("mean", "median", "winsor_mean", "domain_median_mean"),
    num_blocks=12, boundary_weight=4.0, mask_weight=0.25, threshold=0.5,
    trim_q=0.1, activation_bit=None, aggregation_groups=3,
    tail_boundary_weight=0.0, tail_boundary_quantile=0.95,
    activation_thresholds=None,
):
    """Cross-validate the aggregator, then estimate the final map on all probes."""
    total_batches = int(total_batches)
    cv_folds = int(cv_folds)
    if cv_folds < 2 or cv_folds > total_batches:
        raise ValueError("cv_folds must be in [2, total_batches]")
    bit_options = sorted(int(bit) for bit in bit_options)
    candidate_aggregations = tuple(dict.fromkeys(candidate_aggregations))
    if not candidate_aggregations:
        raise ValueError("At least one cross-fit candidate aggregation is required")

    cache = _collect_bl_output_probe_cache(
        model, loader, device, max_batches=total_batches,
        boundary_weight=boundary_weight, mask_weight=mask_weight,
        threshold=threshold,
    )
    if len(cache) < total_batches:
        raise ValueError(
            f"K-fold selection requested {total_batches} batches but collected {len(cache)}"
        )

    values = {
        group: [
            [[0.0] * total_batches for _ in bit_options]
            for _ in range(num_blocks)
        ]
        for group in ("attn", "mlp")
    }
    print(
        f"  K-fold BL probe: batches={total_batches}, folds={cv_folds}, "
        f"candidates={list(candidate_aggregations)}"
    )
    for block_index in range(num_blocks):
        block = model.image_encoder.blocks[block_index]
        for bit_index, bit in enumerate(bit_options):
            for group in ("attn", "mlp"):
                swapped = _swap_block_group_with_quant(
                    block, group, bit, activation_bit,
                    activation_thresholds=activation_thresholds,
                    block_index=block_index,
                )
                try:
                    values[group][block_index][bit_index] = _compute_bl_output_probe_values(
                        model, cache, device,
                        tail_boundary_weight=tail_boundary_weight,
                        tail_boundary_quantile=tail_boundary_quantile,
                        threshold=threshold,
                    )
                finally:
                    _restore_swapped_modules(swapped)
        print(f"  K-fold BL probe block {block_index:02d} complete")

    folds = [list(range(fold, total_batches, cv_folds)) for fold in range(cv_folds)]
    all_indices = list(range(total_batches))

    def build_tables(indices, aggregation):
        attn_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
        mlp_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
        for block_index in range(num_blocks):
            for bit_index in range(len(bit_options)):
                for group, table in (("attn", attn_costs), ("mlp", mlp_costs)):
                    table[block_index, bit_index] = max(
                        0.0,
                        _aggregate_indexed_probe_values(
                            values[group][block_index][bit_index], indices,
                            aggregation, trim_q, aggregation_groups,
                        ),
                    )
        return enforce_nonincreasing_costs(attn_costs), enforce_nonincreasing_costs(mlp_costs)

    fold_scores = {aggregation: [] for aggregation in candidate_aggregations}
    for fold_index, held_out_indices in enumerate(folds):
        held_out = set(held_out_indices)
        estimation_indices = [index for index in all_indices if index not in held_out]
        candidates = []
        unique_maps = {}
        for aggregation in candidate_aggregations:
            attn_costs, mlp_costs = build_tables(estimation_indices, aggregation)
            attn_bits, mlp_bits = dp_block_allocation(
                model, attn_costs, mlp_costs, bit_options, target_avg_bits,
                num_blocks=num_blocks,
            )
            key = _bit_map_key(attn_bits, mlp_bits)
            candidate = {
                "aggregation": aggregation, "attn_bits": attn_bits,
                "mlp_bits": mlp_bits, "map_key": key,
            }
            candidates.append(candidate)
            unique_maps.setdefault(key, candidate)

        held_out_cache = [cache[index] for index in held_out_indices]
        selection_scores = {}
        for key, candidate in unique_maps.items():
            swapped = []
            try:
                for block_index, block in enumerate(model.image_encoder.blocks):
                    swapped.extend(_swap_block_group_with_quant(
                        block, "attn", candidate["attn_bits"][block_index], activation_bit,
                        activation_thresholds=activation_thresholds,
                        block_index=block_index,
                    ))
                    swapped.extend(_swap_block_group_with_quant(
                        block, "mlp", candidate["mlp_bits"][block_index], activation_bit,
                        activation_thresholds=activation_thresholds,
                        block_index=block_index,
                    ))
                selection_scores[key] = _compute_bl_output_probe_cost(
                    model, held_out_cache, device, aggregation="mean",
                    tail_boundary_weight=tail_boundary_weight,
                    tail_boundary_quantile=tail_boundary_quantile,
                    threshold=threshold,
                )
            finally:
                _restore_swapped_modules(swapped)

        for candidate in candidates:
            fold_scores[candidate["aggregation"]].append(
                float(selection_scores[candidate["map_key"]])
            )
        print(
            f"  K-fold BL probe fold {fold_index + 1}/{cv_folds}: "
            + ", ".join(
                f"{aggregation}={fold_scores[aggregation][-1]:.6e}"
                for aggregation in candidate_aggregations
            )
        )

    mean_scores = {
        aggregation: float(np.mean(scores))
        for aggregation, scores in fold_scores.items()
    }
    selected_aggregation = min(candidate_aggregations, key=mean_scores.get)
    final_attn_costs, final_mlp_costs = build_tables(all_indices, selected_aggregation)
    final_attn_bits, final_mlp_bits = dp_block_allocation(
        model, final_attn_costs, final_mlp_costs, bit_options, target_avg_bits,
        num_blocks=num_blocks,
    )
    metadata = {
        "total_batches": total_batches,
        "cv_folds": cv_folds,
        "selection_objective": "out_of_fold_label_free_full_model_boundary_weighted_output_mse",
        "selected_aggregation": selected_aggregation,
        "candidates": [
            {
                "aggregation": aggregation,
                "fold_scores": fold_scores[aggregation],
                "mean_selection_score": mean_scores[aggregation],
            }
            for aggregation in candidate_aggregations
        ],
        "final_bitwidth_map": {
            str(index): {
                "attn": int(final_attn_bits[index]),
                "mlp": int(final_mlp_bits[index]),
            }
            for index in range(num_blocks)
        },
    }
    print(
        f"  K-fold BL probe selected {selected_aggregation} with OOF score="
        f"{mean_scores[selected_aggregation]:.6e}"
    )
    return final_attn_costs, final_mlp_costs, metadata


@torch.no_grad()
def compute_block_bl_output_probe_crossfit_costs(
    model,
    loader,
    device,
    bit_options,
    target_avg_bits,
    total_batches=32,
    selection_batches=8,
    candidate_aggregations=("mean", "median", "winsor_mean", "domain_median_mean"),
    num_blocks=12,
    boundary_weight=4.0,
    mask_weight=0.25,
    threshold=0.5,
    trim_q=0.1,
    activation_bit=None,
    aggregation_groups=3,
    tail_boundary_weight=0.0,
    tail_boundary_quantile=0.95,
    activation_thresholds=None,
):
    """Estimate candidate maps on one calibration fold and select on another."""
    total_batches = int(total_batches)
    selection_batches = int(selection_batches)
    if selection_batches <= 0 or selection_batches >= total_batches:
        raise ValueError("selection_batches must be in (0, total_batches)")
    bit_options = sorted(int(bit) for bit in bit_options)
    candidate_aggregations = tuple(dict.fromkeys(candidate_aggregations))
    if not candidate_aggregations:
        raise ValueError("At least one cross-fit candidate aggregation is required")

    cache = _collect_bl_output_probe_cache(
        model,
        loader,
        device,
        max_batches=total_batches,
        boundary_weight=boundary_weight,
        mask_weight=mask_weight,
        threshold=threshold,
    )
    if len(cache) < total_batches:
        raise ValueError(
            f"Cross-fit requested {total_batches} batches but collected {len(cache)}"
        )
    estimation_cache = cache[:-selection_batches]
    selection_cache = cache[-selection_batches:]
    tables = {
        aggregation: {
            "attn": np.zeros((num_blocks, len(bit_options)), dtype=np.float64),
            "mlp": np.zeros((num_blocks, len(bit_options)), dtype=np.float64),
        }
        for aggregation in candidate_aggregations
    }
    print(
        f"  Cross-fit BL probe: estimate={len(estimation_cache)}, "
        f"select={len(selection_cache)}, candidates={list(candidate_aggregations)}"
    )

    for block_index in range(num_blocks):
        block = model.image_encoder.blocks[block_index]
        for bit_index, bit in enumerate(bit_options):
            for group in ("attn", "mlp"):
                swapped = _swap_block_group_with_quant(
                    block, group, bit, activation_bit,
                    activation_thresholds=activation_thresholds,
                    block_index=block_index,
                )
                try:
                    values = _compute_bl_output_probe_values(
                        model,
                        estimation_cache,
                        device,
                        tail_boundary_weight=tail_boundary_weight,
                        tail_boundary_quantile=tail_boundary_quantile,
                        threshold=threshold,
                    )
                finally:
                    _restore_swapped_modules(swapped)
                for aggregation in candidate_aggregations:
                    tables[aggregation][group][block_index, bit_index] = max(
                        0.0,
                        _aggregate_probe_values(
                            values,
                            aggregation=aggregation,
                            trim_q=trim_q,
                            aggregation_groups=aggregation_groups,
                        ),
                    )
        print(f"  Cross-fit BL probe block {block_index:02d} complete")

    candidates = []
    unique_maps = {}
    for aggregation in candidate_aggregations:
        attn_costs = enforce_nonincreasing_costs(tables[aggregation]["attn"])
        mlp_costs = enforce_nonincreasing_costs(tables[aggregation]["mlp"])
        attn_bits, mlp_bits = dp_block_allocation(
            model,
            attn_costs,
            mlp_costs,
            bit_options,
            target_avg_bits,
            num_blocks=num_blocks,
        )
        key = _bit_map_key(attn_bits, mlp_bits)
        candidate = {
            "aggregation": aggregation,
            "attn_bits": attn_bits,
            "mlp_bits": mlp_bits,
            "attn_costs": attn_costs,
            "mlp_costs": mlp_costs,
            "map_key": key,
        }
        candidates.append(candidate)
        unique_maps.setdefault(key, candidate)

    selection_scores = {}
    for key, candidate in unique_maps.items():
        swapped = []
        try:
            for block_index, block in enumerate(model.image_encoder.blocks):
                swapped.extend(
                    _swap_block_group_with_quant(
                        block,
                        "attn",
                        candidate["attn_bits"][block_index],
                        activation_bit,
                        activation_thresholds=activation_thresholds,
                        block_index=block_index,
                    )
                )
                swapped.extend(
                    _swap_block_group_with_quant(
                        block,
                        "mlp",
                        candidate["mlp_bits"][block_index],
                        activation_bit,
                        activation_thresholds=activation_thresholds,
                        block_index=block_index,
                    )
                )
            selection_scores[key] = _compute_bl_output_probe_cost(
                model,
                selection_cache,
                device,
                aggregation="mean",
                tail_boundary_weight=tail_boundary_weight,
                tail_boundary_quantile=tail_boundary_quantile,
                threshold=threshold,
            )
        finally:
            _restore_swapped_modules(swapped)

    selected = min(candidates, key=lambda item: selection_scores[item["map_key"]])
    metadata_candidates = []
    for candidate in candidates:
        metadata_candidates.append(
            {
                "aggregation": candidate["aggregation"],
                "selection_score": float(selection_scores[candidate["map_key"]]),
                "bitwidth_map": {
                    str(index): {
                        "attn": int(candidate["attn_bits"][index]),
                        "mlp": int(candidate["mlp_bits"][index]),
                    }
                    for index in range(num_blocks)
                },
            }
        )
    metadata = {
        "total_batches": total_batches,
        "estimation_batches": len(estimation_cache),
        "selection_batches": len(selection_cache),
        "selection_objective": "label_free_full_model_boundary_weighted_output_mse",
        "selected_aggregation": selected["aggregation"],
        "candidates": metadata_candidates,
    }
    print(
        f"  Cross-fit selected {selected['aggregation']} with score="
        f"{selection_scores[selected['map_key']]:.6e}"
    )
    return selected["attn_costs"], selected["mlp_costs"], metadata


def compute_linear_bl_output_probe_costs(
    model, loader, device, bit_options, max_batches=16, num_blocks=12,
    boundary_weight=4.0, mask_weight=0.25, threshold=0.5,
    aggregation="mean", trim_q=0.1, activation_bit=None,
    tail_boundary_weight=0.0, tail_boundary_quantile=0.95,
    aggregation_groups=1, activation_thresholds=None):
    """Label-free BL probe over qkv/proj/lin1/lin2 QuantLinear units."""
    bit_options = sorted(bit_options)
    unit_names = ["qkv", "proj", "lin1", "lin2"]
    unit_costs = np.zeros((num_blocks, len(unit_names), len(bit_options)), dtype=np.float64)
    unit_param_counts = np.zeros((num_blocks, len(unit_names)), dtype=np.float64)
    cache = _collect_bl_output_probe_cache(
        model, loader, device, max_batches=max_batches,
        boundary_weight=boundary_weight, mask_weight=mask_weight, threshold=threshold)
    print(
        f"  Linear BL-output-probe cache: batches={len(cache)}, boundary_weight={boundary_weight}, "
        f"mask_weight={mask_weight}, threshold={threshold}, aggregation={aggregation}, "
        f"trim_q={trim_q}, tail_weight={tail_boundary_weight}, "
        f"tail_quantile={tail_boundary_quantile}"
    )

    for l in range(num_blocks):
        block = model.image_encoder.blocks[l]
        modules = {
            "qkv": block.attn.qkv,
            "proj": block.attn.proj,
            "lin1": block.mlp.lin1,
            "lin2": block.mlp.lin2,
        }
        for unit_idx, unit_name in enumerate(unit_names):
            module = modules[unit_name]
            bias_params = module.bias.numel() if module.bias is not None else 0
            unit_param_counts[l, unit_idx] = float(module.weight.numel() + bias_params)
            for bit_idx, bw in enumerate(bit_options):
                swapped = _swap_linear_unit_with_quant(
                    block, unit_name, bw, activation_bit,
                    activation_thresholds=activation_thresholds, block_index=l,
                )
                try:
                    unit_costs[l, unit_idx, bit_idx] = max(
                        0.0, float(_compute_bl_output_probe_cost(
                            model, cache, device, aggregation=aggregation, trim_q=trim_q,
                            tail_boundary_weight=tail_boundary_weight,
                            tail_boundary_quantile=tail_boundary_quantile,
                            threshold=threshold,
                            aggregation_groups=aggregation_groups)))
                finally:
                    _restore_swapped_modules(swapped)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        row = {unit_names[u]: unit_costs[l, u].tolist() for u in range(len(unit_names))}
        print(f"  Linear BL-output-probe block {l:02d}: {row}")

    return unit_costs, unit_param_counts, unit_names


@torch.no_grad()
def _local_group_recon_cost(
    model, loader, device, block_idx, group, bit, max_batches=1,
    activation_bit=None, activation_thresholds=None,
):
    """Local QuantLinear output reconstruction error for one block group.

    This uses the same temporary Brevitas QuantLinear backend as replace_encoder,
    but measures module-local output error rather than final decoder logits.
    The diagnostic run showed this estimator is monotonic across bits, unlike
    full-model boundary-logit perturbation.
    """
    block = model.image_encoder.blocks[block_idx]
    if group == "attn":
        pairs = [
            (block.attn.qkv, _make_quantlinear_like(
                block.attn.qkv, bit, activation_bit,
                None if activation_thresholds is None else activation_thresholds[f"blocks.{block_idx}.attn.qkv"],
            ).eval()),
            (block.attn.proj, _make_quantlinear_like(
                block.attn.proj, bit, activation_bit,
                None if activation_thresholds is None else activation_thresholds[f"blocks.{block_idx}.attn.proj"],
            ).eval()),
        ]
    elif group == "mlp":
        pairs = [
            (block.mlp.lin1, _make_quantlinear_like(
                block.mlp.lin1, bit, activation_bit,
                None if activation_thresholds is None else activation_thresholds[f"blocks.{block_idx}.mlp.lin1"],
            ).eval()),
            (block.mlp.lin2, _make_quantlinear_like(
                block.mlp.lin2, bit, activation_bit,
                None if activation_thresholds is None else activation_thresholds[f"blocks.{block_idx}.mlp.lin2"],
            ).eval()),
        ]
    else:
        raise ValueError(group)

    acc = {"num": 0.0, "den": 0.0}
    handles = []
    for module, qmodule in pairs:
        def make_hook(qlinear):
            def hook(_module, inputs, output):
                x = inputs[0].detach()
                y = output.detach()
                yq = qlinear(x)
                acc["num"] += float((yq - y).pow(2).sum().item())
                acc["den"] += float(y.pow(2).sum().item()) + 1e-12
            return hook
        handles.append(module.register_forward_hook(make_hook(qmodule)))

    try:
        model.eval()
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            imgs = batch["image"].to(device)
            _ = model.image_encoder(imgs)
            del imgs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
        for _, qmodule in pairs:
            del qmodule
    return acc["num"] / max(acc["den"], 1e-12)


def compute_block_local_recon_costs(
    model, loader, device, bit_options, max_batches=1, num_blocks=12,
    activation_bit=None, activation_thresholds=None,
):
    """Block attn/mlp local QuantLinear reconstruction cost table."""
    bit_options = sorted(bit_options)
    attn_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    mlp_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    for l in range(num_blocks):
        for bit_idx, bw in enumerate(bit_options):
            attn_costs[l, bit_idx] = max(0.0, float(_local_group_recon_cost(
                model, loader, device, l, "attn", bw, max_batches=max_batches,
                activation_bit=activation_bit, activation_thresholds=activation_thresholds)))
            mlp_costs[l, bit_idx] = max(0.0, float(_local_group_recon_cost(
                model, loader, device, l, "mlp", bw, max_batches=max_batches,
                activation_bit=activation_bit, activation_thresholds=activation_thresholds)))
        print(f"  Local-recon block {l:02d}: attn={attn_costs[l].tolist()} mlp={mlp_costs[l].tolist()}")
    return attn_costs, mlp_costs


def compute_block_bl_recon_probe_costs(
    model, loader, device, bit_options, max_batches=16, local_batches=1, num_blocks=12,
    boundary_weight=4.0, mask_weight=0.25, threshold=0.5, reference_bit=4,
    aggregation="mean", trim_q=0.1, activation_bit=None,
    activation_thresholds=None):
    """Stable boundary-aware cost: local recon D_g(b) times bit-independent BL sensitivity.

    Full-model boundary-logit perturbation is useful as a boundary sensitivity
    signal but is too noisy as a per-bit cost table. This estimator probes the
    final boundary-logit perturbation at one reference bit only, converts it to a
    nonnegative per-group sensitivity, and uses local QuantLinear reconstruction
    error for the per-bit curve. If local recon is monotonic, the product is
    monotonic by construction up to numerical noise.
    """
    bit_options = sorted([int(b) for b in bit_options])
    if int(reference_bit) not in bit_options:
        reference_bit = min(bit_options, key=lambda b: abs(b - int(reference_bit)))
    reference_bit = int(reference_bit)
    ref_idx = bit_options.index(reference_bit)

    print(
        f"  BL-recon-probe: local_batches={local_batches}, full_probe_batches={max_batches}, "
        f"reference_bit={reference_bit}, boundary_weight={boundary_weight}, "
        f"mask_weight={mask_weight}, threshold={threshold}, aggregation={aggregation}, "
        f"trim_q={trim_q}"
    )
    local_attn, local_mlp = compute_block_local_recon_costs(
        model, loader, device, bit_options, max_batches=local_batches, num_blocks=num_blocks,
        activation_bit=activation_bit, activation_thresholds=activation_thresholds)
    ref_attn, ref_mlp = compute_block_bl_output_probe_costs(
        model, loader, device, [reference_bit], max_batches=max_batches, num_blocks=num_blocks,
        boundary_weight=boundary_weight, mask_weight=mask_weight, threshold=threshold,
        aggregation=aggregation, trim_q=trim_q, activation_bit=activation_bit,
        activation_thresholds=activation_thresholds)

    eps = 1e-12
    attn_sens = ref_attn[:, 0] / np.maximum(local_attn[:, ref_idx], eps)
    mlp_sens = ref_mlp[:, 0] / np.maximum(local_mlp[:, ref_idx], eps)
    attn_costs = local_attn * attn_sens[:, None]
    mlp_costs = local_mlp * mlp_sens[:, None]
    print(f"  BL-recon sensitivity attn={attn_sens.tolist()} mlp={mlp_sens.tolist()}")
    return attn_costs, mlp_costs


def compute_block_loss_probe_costs(model, loader, device, bit_options, max_batches=16, num_blocks=12):
    """Measure block-level calibration loss increase after temporary quantization."""
    bit_options = sorted(bit_options)
    attn_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    mlp_costs = np.zeros((num_blocks, len(bit_options)), dtype=np.float64)
    base_loss = compute_probe_loss(model, loader, device, max_batches=max_batches)
    print(f"  Loss-probe base calibration loss={base_loss:.6f} batches={max_batches}")

    for l in range(num_blocks):
        block = model.image_encoder.blocks[l]
        for bit_idx, bw in enumerate(bit_options):
            saved = [
                (block.attn.qkv, _quantize_linear_inplace(block.attn.qkv, bw)),
                (block.attn.proj, _quantize_linear_inplace(block.attn.proj, bw)),
            ]
            loss = compute_probe_loss(model, loader, device, max_batches=max_batches)
            attn_costs[l, bit_idx] = max(0.0, float(loss - base_loss))
            for mod, state in saved:
                _restore_linear(mod, state)

            saved = [
                (block.mlp.lin1, _quantize_linear_inplace(block.mlp.lin1, bw)),
                (block.mlp.lin2, _quantize_linear_inplace(block.mlp.lin2, bw)),
            ]
            loss = compute_probe_loss(model, loader, device, max_batches=max_batches)
            mlp_costs[l, bit_idx] = max(0.0, float(loss - base_loss))
            for mod, state in saved:
                _restore_linear(mod, state)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"  Loss-probe block {l:02d}: attn={attn_costs[l].tolist()} mlp={mlp_costs[l].tolist()}")

    return attn_costs, mlp_costs


def full_finetune_fair(
    model, train_loader, val_loaders, names, device, n_epochs, lr, patience,
    select_best_by="val_loss", max_ft_batches=None, max_eval_batches=None,
    eval_empty_cache=True):
    if select_best_by not in {"val_loss", "composite", "dice", "bf1"}:
        raise ValueError(f"Unsupported select_best_by={select_best_by}")
    from torch.utils.checkpoint import checkpoint as ckpt_fn
    _orig = model.image_encoder.forward
    def _cf(x):
        x = model.image_encoder.patch_embed(x)
        if model.image_encoder.pos_embed is not None: x = x + model.image_encoder.pos_embed
        for blk in model.image_encoder.blocks:
            x = ckpt_fn(blk, x, use_reentrant=False) if model.training else blk(x)
        return model.image_encoder.neck(x.permute(0, 3, 1, 2))
    model.image_encoder.forward = _cf

    for p in model.image_encoder.parameters(): p.requires_grad_(True)
    for p in model.mask_decoder.parameters(): p.requires_grad_(True)
    for p in model.prompt_encoder.parameters(): p.requires_grad_(False)

    params = list(model.image_encoder.parameters()) + list(model.mask_decoder.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_epochs, eta_min=lr * 0.01)
    best_s, pc = None, 0
    history = []
    best_scores = {
        "val_loss": (float("inf"), None),
        "dice": (-float("inf"), None),
        "bf1": (-float("inf"), None),
        "hd95": (float("inf"), None),
        "composite": (-float("inf"), None),
    }

    def composite_score(metrics):
        hd95_norm = max(0.0, 1.0 - metrics["mean_hd95"] / 20.0)
        return metrics["mean_dice"] + metrics["mean_boundary_f1"] + hd95_norm

    def score_for_selection(row):
        if select_best_by == "val_loss":
            return -row["val_loss"]
        if select_best_by == "dice":
            return row["mean_dice"]
        if select_best_by == "bf1":
            return row["mean_boundary_f1"]
        return row["composite"]

    best_select_score = -float("inf")
    best_select_epoch = None

    for ep in range(n_epochs):
        model.train()
        el, nb = 0.0, 0
        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"FT{ep+1}", leave=False)):
            if max_ft_batches is not None and batch_idx >= max_ft_batches:
                break
            imgs = batch["image"].to(device)
            gt_256 = batch["mask_256"].to(device).float()
            bbs = batch["bbox"].to(device).float()
            if bbs.dim() == 2: bbs = bbs[:, None, :]

            opt.zero_grad(set_to_none=True)
            emb = model.image_encoder(imgs)
            with torch.no_grad():
                se, de = model.prompt_encoder(points=None, boxes=bbs, masks=None)
            low_res, _ = model.mask_decoder(image_embeddings=emb, image_pe=model.prompt_encoder.get_dense_pe(),
                                            sparse_prompt_embeddings=se, dense_prompt_embeddings=de,
                                            multimask_output=False)
            loss = _seg_loss_256(low_res, gt_256)
            del emb, low_res
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            el += loss.item()
            nb += 1

        sch.step()
        train_loss = el / max(nb, 1)
        val_all = eval_all_with_val_loss(
            model, val_loaders, names, device,
            max_batches=max_eval_batches, empty_cache=eval_empty_cache)
        val_loss = val_all["val_loss"]
        fv = val_all["macro"]
        comp = composite_score(fv)
        row = {
            "epoch": ep + 1,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "mean_dice": float(fv["mean_dice"]),
            "mean_iou": float(fv["mean_iou"]),
            "mean_boundary_f1": float(fv["mean_boundary_f1"]),
            "mean_hd95": float(fv["mean_hd95"]),
            "composite": float(comp),
        }
        for extra_key in ("mean_assd", "mean_nsd_3", "mean_boundary_iou_3"):
            if extra_key in fv:
                row[extra_key] = float(fv[extra_key])
        history.append(row)
        print(f"  Epoch {ep+1:02d}/{n_epochs}  train={train_loss:.4f} val={val_loss:.4f}  "
              f"Dice={fv['mean_dice']:.4f} BF1={fv['mean_boundary_f1']:.4f} HD95={fv['mean_hd95']:.1f} composite={comp:.4f}")

        if val_loss < best_scores["val_loss"][0]:
            best_scores["val_loss"] = (float(val_loss), row.copy())
        if fv["mean_dice"] > best_scores["dice"][0]:
            best_scores["dice"] = (float(fv["mean_dice"]), row.copy())
        if fv["mean_boundary_f1"] > best_scores["bf1"][0]:
            best_scores["bf1"] = (float(fv["mean_boundary_f1"]), row.copy())
        if fv["mean_hd95"] < best_scores["hd95"][0]:
            best_scores["hd95"] = (float(fv["mean_hd95"]), row.copy())
        if comp > best_scores["composite"][0]:
            best_scores["composite"] = (float(comp), row.copy())

        select_score = score_for_selection(row)
        if select_score > best_select_score:
            best_select_score = select_score
            best_select_epoch = ep + 1
            pc = 0
            best_s = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"    best {select_best_by} at epoch {best_select_epoch}")
        else:
            pc += 1
            if pc >= patience:
                print(f"  Early stop at epoch {ep+1}")
                break

    if best_s:
        model.load_state_dict(best_s)
        model.to(device)
    model.image_encoder.forward = _orig
    model.eval()
    best_epochs = {k: v[1] for k, v in best_scores.items()}
    return model, {
        "select_best_by": select_best_by,
        "selected_epoch": best_select_epoch,
        "epoch_history": history,
        "best_epochs": best_epochs,
    }


def replace_encoder(model, head_bits, neuron_bits, bit_options, protected, allocation_unit="fine", protected_bit=None, fixed_activation_bit=None):
    """Algorithm 1, line 11. Install the chosen bits in the image encoder.

    For block allocations, qkv/proj share one width and lin1/lin2 share
    another. Both pairs keep the same A3 activation operator as the probes.
    Return the deployed per-projection map for the line 12 record.
    """
    import brevitas.nn as qnn; import brevitas.quant as quant
    mlp_dim = model.image_encoder.blocks[0].mlp.lin1.weight.shape[0]
    _d = next(model.parameters()).device; bm = {}
    if protected_bit is None:
        protected_bit = max(bit_options)
    for l in range(12):
        block = model.image_encoder.blocks[l]; m = {}
        pr = l in protected; mx = max(bit_options)
        if allocation_unit == "linear":
            unit_bits = head_bits[l]
            qkv_bit, proj_bit, lin1_bit, lin2_bit = [int(x) for x in unit_bits]
            if pr:
                qkv_bit = proj_bit = lin1_bit = lin2_bit = int(protected_bit)
            m.update({"qkv": qkv_bit, "proj": proj_bit, "lin1": lin1_bit, "lin2": lin2_bit})
            linear_bits = {"qkv": qkv_bit, "proj": proj_bit, "lin1": lin1_bit, "lin2": lin2_bit}
        elif allocation_unit == "block":
            ab = protected_bit if pr else int(head_bits[l])
            linear_bits = {"qkv": int(ab), "proj": int(ab)}
        else:
            hb = head_bits[l*12:(l+1)*12]
            ab = protected_bit if pr else min(bit_options, key=lambda b: abs(b - hb.mean()))
            linear_bits = {"qkv": int(ab), "proj": int(ab)}
        if allocation_unit != "linear":
            m["attn"] = int(ab)
        for a in ("qkv","proj"):
            o = getattr(block.attn, a)
            ab = linear_bits[a]
            q = qnn.QuantLinear(o.in_features, o.out_features, bias=o.bias is not None,
                                 weight_quant=quant.Int8WeightPerTensorFloat, input_quant=quant.Int8ActPerTensorFloat,
                                 weight_bit_width=int(ab), input_bit_width=int(ab if fixed_activation_bit is None else fixed_activation_bit), return_quant_tensor=False).to(_d)
            with torch.no_grad(): q.weight.data.copy_(o.weight.data); (q.bias.data.copy_(o.bias.data) if o.bias is not None else None)
            setattr(block.attn, a, q)
        if allocation_unit == "linear":
            linear_bits.update({"lin1": int(linear_bits["lin1"]), "lin2": int(linear_bits["lin2"])})
        elif allocation_unit == "block":
            mb = protected_bit if pr else int(neuron_bits[l])
            linear_bits.update({"lin1": int(mb), "lin2": int(mb)})
        else:
            nb = neuron_bits[l*mlp_dim:(l+1)*mlp_dim]
            mb = protected_bit if pr else min(bit_options, key=lambda b: abs(b - nb.mean()))
            linear_bits.update({"lin1": int(mb), "lin2": int(mb)})
        if allocation_unit != "linear":
            m["mlp"] = int(mb)
        for a in ("lin1","lin2"):
            o = getattr(block.mlp, a)
            mb = linear_bits[a]
            q = qnn.QuantLinear(o.in_features, o.out_features, bias=o.bias is not None,
                                 weight_quant=quant.Int8WeightPerTensorFloat, input_quant=quant.Int8ActPerTensorFloat,
                                 weight_bit_width=int(mb), input_bit_width=int(mb if fixed_activation_bit is None else fixed_activation_bit), return_quant_tensor=False).to(_d)
            with torch.no_grad(): q.weight.data.copy_(o.weight.data); (q.bias.data.copy_(o.bias.data) if o.bias is not None else None)
            setattr(block.mlp, a, q)
        bm[l] = m
        if allocation_unit == "linear":
            print(f"  Block {l:2d}: qkv={m['qkv']}bit proj={m['proj']}bit lin1={m['lin1']}bit lin2={m['lin2']}bit")
        else:
            print(f"  Block {l:2d}: attn={int(ab)}bit mlp={int(mb)}bit")
    return model, bm


def prepare_activation_conditioned_fisher_anchor(
    model, activation_thresholds, anchor_weight_bit=4, activation_bit=4,
):
    """Build and freeze the all-W4/A4 anchor used by AC-JBL-Core Fisher."""
    if int(anchor_weight_bit) != 4 or int(activation_bit) != 4:
        raise ValueError("AC-JBL-Core currently requires an all-W4/A4 anchor")
    anchor_bits = np.full(12, int(anchor_weight_bit), dtype=np.int64)
    model, bitwidth_map = replace_encoder(
        model,
        anchor_bits,
        anchor_bits,
        [int(anchor_weight_bit)],
        protected=[],
        allocation_unit="block",
        protected_bit=int(anchor_weight_bit),
        fixed_activation_bit=int(activation_bit),
    )
    deployment = apply_activation_thresholds(
        model, activation_thresholds, expected_modules=48
    )
    verification = verify_activation_thresholds_frozen(
        model, activation_thresholds, expected_modules=48
    )
    trainable_parameter_names = {
        f"{name}.weight" for name in encoder_linear_modules(model)
    }
    named_parameters = dict(model.image_encoder.named_parameters())
    missing = sorted(trainable_parameter_names - set(named_parameters))
    if missing:
        raise RuntimeError(
            f"AC-JBL-Core anchor is missing QuantLinear weights: {missing[:5]}"
        )
    return model, trainable_parameter_names, {
        "enabled": True,
        "anchor_weight_bit": int(anchor_weight_bit),
        "anchor_activation_bit": int(activation_bit),
        "anchor_policy": "all-W4/A4-with-frozen-feature-edge-thresholds",
        "bitwidth_map": bitwidth_map,
        "trainable_parameter_count": len(trainable_parameter_names),
        "trainable_parameters": sorted(trainable_parameter_names),
        "deployment": deployment,
        "pre_fisher_freeze_check": verification,
    }


def load_cached_baseline(path):
    with open(path, "r") as f:
        data = json.load(f)
    if "baseline" in data and "baseline_per_dataset" in data:
        return {
            "macro": data["baseline"],
            "per_dataset": data["baseline_per_dataset"],
            "per_case": data.get("baseline_per_case"),
        }
    if "final" in data and "final_per_dataset" in data:
        return {
            "macro": data["final"],
            "per_dataset": data["final_per_dataset"],
            "per_case": data.get("final_per_case"),
        }
    if "macro" in data and "per_dataset" in data:
        return {
            "macro": data["macro"],
            "per_dataset": data["per_dataset"],
            "per_case": data.get("per_case"),
        }
    metric_keys = {"mean_dice", "mean_iou", "mean_boundary_f1", "mean_hd95", "mean_assd", "mean_nsd_3", "mean_boundary_iou_3"}
    flat = {k: data[k] for k in metric_keys if k in data}
    required_flat = {"mean_dice", "mean_iou", "mean_boundary_f1", "mean_hd95"}
    if required_flat.issubset(flat):
        return {"macro": flat, "per_dataset": {}, "per_case": None}
    raise ValueError(f"Cannot parse baseline cache: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--medsam_ckpt", default="checkpoints/medsam_vit_b.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", default="results/quant_bl_marginal")
    parser.add_argument("--data_roots", nargs="+", default=["data/Kvasir-SEG","data/CVC-ColonDB","data/CVC-ClinicDB"])
    parser.add_argument("--dataset_names", nargs="+", default=["Kvasir","ColonDB","ClinicDB"])
    parser.add_argument("--cal_sizes", nargs="+", type=int, default=[64,38,26])
    parser.add_argument("--pi_r", nargs="+", type=float, default=[0.5,0.3,0.2])
    parser.add_argument("--cal_bs", type=int, default=1)
    parser.add_argument("--recovery_bs", type=int, default=1)
    parser.add_argument("--ft_bs", type=int, default=4)
    parser.add_argument("--eval_bs", type=int, default=8)
    parser.add_argument("--nw", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=None,
                        help="Dataset split seed. Defaults to --seed for backward compatibility.")
    parser.add_argument("--train_seed", type=int, default=None,
                        help="Training/recovery/DataLoader RNG seed. Defaults to --seed for backward compatibility.")
    parser.add_argument("--calibration_seed", type=int, default=43,
                        help="Select the calibration subset inside the calibration-source pool.")
    parser.add_argument("--calibration_order", choices=["balanced", "concat"], default="balanced",
                        help="Order combined calibration samples; balanced uses domain round-robin.")
    parser.add_argument("--bit_options", nargs="+", type=int, default=[2,3,4,5,6,7,8])
    parser.add_argument("--target_avg_bits", type=float, default=4.0)
    parser.add_argument("--fixed_activation_bit", type=int, default=None,
                        help="Fix all deployed QuantLinear input activations to this bit.")
    parser.add_argument(
        "--activation_calibration",
        choices=[
            "none",
            "fp32_percentile",
            "feature_edge_frozen",
            "feature_edge_anchored",
        ],
        default="none",
        help="Calibrate Brevitas input thresholds from label-free FP32 Linear inputs.",
    )
    parser.add_argument("--activation_calibration_batches", type=int, default=32)
    parser.add_argument(
        "--activation_threshold_source",
        default=None,
        help="Validated Feature-Edge W8A4 results.json supplying frozen thresholds.",
    )
    parser.add_argument("--activation_percentile", type=float, default=99.999)
    parser.add_argument(
        "--activation_stat_aggregation",
        choices=["mean", "median"],
        default="mean",
    )
    parser.add_argument(
        "--bias_correction",
        choices=[
            "none",
            "feature_edge_oof_mean",
            "feature_edge_oof_grouped_mean",
        ],
        default="none",
        help=(
            "Optionally apply image-only local mean QuantLinear bias correction "
            "selected by four-fold Feature-Edge OOF."
        ),
    )
    parser.add_argument(
        "--bias_proxy_gate_only",
        action="store_true",
        help="Run grouped OOF proxy selection and stop before held-out evaluation.",
    )
    parser.add_argument(
        "--bias_deployment_alpha",
        type=float,
        choices=[0.0, 0.5, 1.0],
        default=None,
        help=(
            "Optionally freeze the deployed global bias multiplier while still "
            "recording all four-fold OOF proxy scores."
        ),
    )
    parser.add_argument("--probe_activation_policy", choices=["deployment", "match_weight"], default="deployment",
                        help="Use deployed activation bits or weight-matched activations during quantization probing.")
    parser.add_argument("--fisher_mode", choices=["bl", "bl_normalized", "bl_separable", "bl_logit_probe", "standard", "none", "loss_probe", "bl_output_probe", "bl_recon_probe", "output_mse_probe", "boundary_only_probe", "bl_displacement_probe"], default="bl_output_probe",
                        help="Importance source. Default is label-free BL output perturbation; bl_normalized uses mean BCE + normalized boundary BCE + Dice.")
    parser.add_argument(
        "--normalized_bl_base_weight",
        type=float,
        default=1.0,
        help="Mean-BCE coefficient for normalized or separable BL Fisher.",
    )
    parser.add_argument(
        "--normalized_bl_boundary_weight",
        type=float,
        default=1.0,
        help="Boundary-normalized BCE coefficient for fisher_mode=bl_normalized.",
    )
    parser.add_argument(
        "--normalized_bl_dice_weight",
        type=float,
        default=1.0,
        help="Soft-Dice coefficient for fisher_mode=bl_normalized.",
    )
    parser.add_argument(
        "--normalized_bl_boundary_source",
        choices=["band", "leverage"],
        default="leverage",
        help="Use the literal GT boundary band B(x) or the historical inverse-slope leverage map.",
    )
    parser.add_argument("--allocation_mode", choices=["legacy", "true_marginal"], default="true_marginal",
                        help="legacy uses aggregate scores; true_marginal uses per-bit distortion deltas.")
    parser.add_argument("--allocation_unit", choices=["fine", "block", "linear"], default="block",
                        help="fine allocates heads/neurons then rounds per block; block allocates attn/mlp; linear allocates qkv/proj/lin1/lin2.")
    parser.add_argument("--allocation_solver", choices=["greedy", "dp"], default="dp",
                        help="Allocation solver for true-marginal objectives. dp currently supports allocation_unit=block.")
    parser.add_argument(
        "--cost_weight_quant_granularity",
        choices=["per_tensor", "per_channel"],
        default="per_tensor",
        help="Weight quantizer used by analytical cost tables; per_tensor matches deployed Brevitas QuantLinear.",
    )
    parser.add_argument(
        "--cost_include_bias_quant_error",
        action="store_true",
        help="Include bias quantization error in analytical costs; disabled because deployed biases stay floating point.",
    )
    parser.add_argument("--loss_probe_batches", type=int, default=16,
                        help="Calibration batches for fisher_mode=loss_probe; block allocation only.")
    parser.add_argument("--output_probe_selection_batches", type=int, default=0,
                        help="Batches reserved from loss_probe_batches for label-free cross-fit map selection.")
    parser.add_argument("--output_probe_cv_folds", type=int, default=0,
                        help="Cross-validation folds used to select aggregation before refitting on all probe batches.")
    parser.add_argument(
        "--output_probe_candidate_aggregations",
        nargs="+",
        choices=["mean", "median", "winsor_mean", "trimmed_mean", "domain_median_mean"],
        default=["mean", "median", "winsor_mean", "domain_median_mean"],
        help="Preregistered aggregation candidates for cross-fit map selection.",
    )
    parser.add_argument("--output_probe_boundary_weight", type=float, default=4.0,
                        help="Pseudo-boundary leverage weight for fisher_mode=bl_output_probe.")
    parser.add_argument("--output_probe_mask_weight", type=float, default=0.25,
                        help="Pseudo-mask region weight for fisher_mode=bl_output_probe.")
    parser.add_argument("--output_probe_threshold", type=float, default=0.5,
                        help="FP32 probability threshold used to form pseudo masks for bl_output_probe.")
    parser.add_argument("--output_probe_aggregation", choices=["mean", "median", "winsor_mean", "trimmed_mean", "domain_median_mean"], default="mean",
                        help="How to aggregate per-batch label-free output-probe losses; robust modes reduce tail-sample dominance.")
    parser.add_argument("--output_probe_trim_q", type=float, default=0.1,
                        help="Quantile used by winsor_mean/trimmed_mean output-probe aggregation. Must be in [0, 0.5).")
    parser.add_argument("--output_probe_tail_boundary_weight", type=float, default=0.0,
                        help="Weight of label-free boundary-union tail disagreement in bl_output_probe costs.")
    parser.add_argument("--output_probe_tail_boundary_quantile", type=float, default=0.95,
                        help="Tail quantile for boundary-union disagreement in bl_output_probe costs.")
    parser.add_argument("--output_probe_reference_bit", type=int, default=4,
                        help="Reference bit used to estimate bit-independent BL sensitivity for bl_recon_probe.")
    parser.add_argument("--local_recon_batches", type=int, default=1,
                        help="Calibration batches for local QuantLinear reconstruction in bl_recon_probe.")
    parser.add_argument(
        "--boundary_source", choices=["pseudo", "gt"], default="pseudo",
        help="Use the FP32 pseudo mask for the main method or GT only for oracle diagnostics.",
    )
    parser.add_argument("--boundary_band_radius", type=int, default=2)
    parser.add_argument("--boundary_radius_sensitivity", action="store_true",
                        help="Appendix D, Table S3. Vary only the Polyp probe radius.")
    parser.add_argument("--slope_floor_quantile", type=float, default=0.05)
    parser.add_argument("--slope_operator", choices=["sobel"], default="sobel")
    parser.add_argument("--slope_min", type=float, default=1e-6)
    parser.add_argument(
        "--empty_boundary_fallback",
        choices=["boundary_only"],
        default="boundary_only",
    )
    parser.add_argument("--enforce_cost_monotonicity", action="store_true",
                        help="Apply a conservative envelope so per-unit D(low bit) >= D(high bit) before allocation.")
    parser.add_argument("--save_cost_tables", action="store_true", default=True,
                        help="Save block/linear per-bit cost tables into results.json for allocation auditing.")
    parser.add_argument("--no_save_cost_tables", dest="save_cost_tables", action="store_false",
                        help="Do not save per-bit cost tables into results.json.")
    parser.add_argument("--protected_blocks", nargs="*", type=int, default=[],
                        help="Blocks to hard-protect at protected_bit_width; default disables hard protection.")
    parser.add_argument("--protected_bit_width", type=int, default=None,
                        help="Bit width for protected blocks. Only used when --protected_blocks is non-empty; defaults to max(bit_options).")
    parser.add_argument("--recovery_steps", "--qat_steps", dest="recovery_steps", type=int, default=100)
    parser.add_argument("--recovery_lr", "--qat_lr", dest="recovery_lr", type=float, default=1e-5)
    parser.add_argument("--feat_distill_weight", type=float, default=0.5)
    parser.add_argument("--boundary_loss_weight", type=float, default=1.0)
    parser.add_argument("--logit_distill_weight", type=float, default=2.0)
    parser.add_argument("--freq_pred_loss_weight", type=float, default=0.5)
    parser.add_argument("--boundary_freq_gamma", "--gamma", dest="boundary_freq_gamma", type=float, default=1.0)
    parser.add_argument("--contour_loss_weight", type=float, default=1.0)
    parser.add_argument("--ft_epochs", type=int, default=20)
    parser.add_argument("--ft_lr", type=float, default=1e-4)
    parser.add_argument("--ft_patience", type=int, default=5)
    parser.add_argument("--select_best_by", choices=["val_loss", "composite", "dice", "bf1"], default="val_loss")
    add_quant_protocol_args(parser)
    parser.add_argument("--max_ft_batches", type=int, default=None,
                        help="Debug only: limit FT batches per epoch; default runs full train loader.")
    parser.add_argument("--max_eval_batches", type=int, default=None,
                        help="Debug only: limit eval/val-loss batches per dataset; default runs full eval.")
    parser.add_argument("--baseline_cache", default=None,
                        help="Optional results.json to reuse baseline metrics from the same split/settings.")
    parser.add_argument("--allocation_cache", default=None,
                        help="Optional results.json whose block bitwidth_map is reused instead of recomputing allocation.")
    parser.add_argument(
        "--locked_manifest_dir",
        default="manifests/locked",
        help="Preregistered BD-MPQ calibration/diagnostic/evaluation manifests.",
    )
    parser.add_argument("--skip_baseline_eval", action="store_true",
                        help="Skip baseline eval when only quantized final metrics are needed.")
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--eval_empty_cache", dest="eval_empty_cache", action="store_true",
                             help="Call torch.cuda.empty_cache() after eval batches (default).")
    cache_group.add_argument("--no_eval_empty_cache", dest="eval_empty_cache", action="store_false",
                             help="Do not empty CUDA cache after eval batches; faster on high-memory GPUs.")
    parser.set_defaults(eval_empty_cache=False)
    args = parser.parse_args()
    if args.bias_proxy_gate_only and args.bias_correction != "feature_edge_oof_grouped_mean":
        parser.error(
            "--bias_proxy_gate_only requires "
            "--bias_correction feature_edge_oof_grouped_mean"
        )
    probe_activation_bit = args.fixed_activation_bit if args.probe_activation_policy == "deployment" else None

    if args.split_seed is None:
        args.split_seed = args.seed
    if args.train_seed is None:
        args.train_seed = args.seed
    if args.output_probe_tail_boundary_weight < 0.0:
        raise ValueError("--output_probe_tail_boundary_weight must be non-negative")
    displacement_modes = {
        "output_mse_probe",
        "boundary_only_probe",
        "bl_displacement_probe",
    }
    if args.boundary_radius_sensitivity:
        # Appendix D, Table S3 is a separate post-hoc protocol. Never
        # relax the radius lock for the matched study or ISIC transfer.
        if (args.fisher_mode != "boundary_only_probe" or args.boundary_source != "pseudo"
                or args.dataset_names != ["Kvasir", "ColonDB", "ClinicDB"]
                or args.boundary_band_radius not in (1, 2, 3, 4)
                or args.calibration_seed not in (43, 44, 45) or args.split_seed != 42
                or args.cal_sizes != [64, 38, 26] or args.calibration_order != "balanced"
                or args.cal_bs != 1 or args.eval_scope != "all_non_calibration"
                or args.eval_exclude_calibration_sizes != [11, 11, 10]
                or not args.formal_ptq):
            raise ValueError("Radius sensitivity requires the Table S3 Polyp protocol")
    if args.boundary_band_radius < 0:
        raise ValueError("--boundary_band_radius must be non-negative")
    if not 0.0 <= args.slope_floor_quantile <= 1.0:
        raise ValueError("--slope_floor_quantile must be in [0, 1]")
    if args.slope_min <= 0.0:
        raise ValueError("--slope_min must be positive")
    if args.fisher_mode in displacement_modes:
        locked_errors = []
        if args.fixed_activation_bit != 3:
            locked_errors.append("fixed_activation_bit=3")
        if args.probe_activation_policy != "deployment":
            locked_errors.append("probe_activation_policy=deployment")
        if args.activation_calibration != "none":
            locked_errors.append("activation_calibration=none")
        if args.bit_options != [2, 3, 4, 5, 6, 7, 8]:
            locked_errors.append("bit_options=2..8")
        if abs(float(args.target_avg_bits) - 3.0) > 1e-12:
            locked_errors.append("target_avg_bits=3.0")
        if args.allocation_mode != "true_marginal":
            locked_errors.append("allocation_mode=true_marginal")
        if args.allocation_unit != "block":
            locked_errors.append("allocation_unit=block")
        if args.allocation_solver != "dp":
            locked_errors.append("allocation_solver=dp")
        if not args.enforce_cost_monotonicity:
            locked_errors.append("enforce_cost_monotonicity=true")
        if args.cost_weight_quant_granularity != "per_tensor":
            locked_errors.append("cost_weight_quant_granularity=per_tensor")
        if args.cost_include_bias_quant_error:
            locked_errors.append("cost_include_bias_quant_error=false")
        if args.protected_blocks:
            locked_errors.append("protected_blocks=[]")
        if args.loss_probe_batches != 32:
            locked_errors.append("loss_probe_batches=32")
        if args.output_probe_aggregation != "mean":
            locked_errors.append("output_probe_aggregation=mean")
        if args.protocol != "ptq_only":
            locked_errors.append("protocol=ptq_only")
        if args.eval_bs != 1:
            locked_errors.append("eval_bs=1")
        if args.boundary_band_radius != 2 and not args.boundary_radius_sensitivity:
            locked_errors.append("boundary_band_radius=2")
        if abs(float(args.slope_floor_quantile) - 0.05) > 1e-12:
            locked_errors.append("slope_floor_quantile=0.05")
        if args.slope_operator != "sobel":
            locked_errors.append("slope_operator=sobel")
        if abs(float(args.slope_min) - 1e-6) > 1e-15:
            locked_errors.append("slope_min=1e-6")
        if args.empty_boundary_fallback != "boundary_only":
            locked_errors.append("empty_boundary_fallback=boundary_only")
        if args.fisher_mode in {"boundary_only_probe", "bl_displacement_probe"} and args.boundary_source not in {"pseudo", "gt"}:
            locked_errors.append("boundary_source=pseudo|gt")
        if locked_errors:
            raise ValueError(
                "Locked Boundary-Displacement protocol violation: "
                + ", ".join(locked_errors)
            )
    if args.activation_calibration_batches <= 0:
        raise ValueError("--activation_calibration_batches must be positive")
    if not 0.0 < args.activation_percentile <= 100.0:
        raise ValueError("--activation_percentile must be in (0, 100]")
    if args.activation_calibration != "none" and args.fixed_activation_bit is None:
        raise ValueError("Activation calibration requires --fixed_activation_bit")
    if args.activation_calibration == "feature_edge_frozen":
        if args.fixed_activation_bit != 4:
            raise ValueError("Frozen Feature-Edge transfer requires fixed A4")
        if not args.activation_threshold_source:
            raise ValueError("Frozen Feature-Edge transfer requires --activation_threshold_source")
        if not args.baseline_cache:
            raise ValueError("Frozen Feature-Edge transfer requires --baseline_cache")
        if args.protocol != "ptq_only":
            raise ValueError("Frozen Feature-Edge transfer requires --protocol ptq_only")
        if not args.allocation_cache and (
            args.fisher_mode != "bl"
            or args.bit_options != [3, 4, 5]
            or abs(float(args.target_avg_bits) - 4.0) > 1e-12
            or args.allocation_mode != "true_marginal"
            or args.allocation_unit != "block"
            or args.allocation_solver != "dp"
            or not args.enforce_cost_monotonicity
            or args.cost_weight_quant_granularity != "per_tensor"
            or args.cost_include_bias_quant_error
            or args.protected_blocks
            or [float(value) for value in args.pi_r] != [0.5, 0.3, 0.2]
        ):
            raise ValueError(
                "AC-JBL-Core requires BL Fisher, bits {3,4,5}, exact AvgW4, "
                "block true-marginal monotonic DP, per-tensor weight error, "
                "no bias/protection, and pi_r=0.5/0.3/0.2"
            )
        if args.max_eval_batches is not None:
            raise ValueError("Frozen Feature-Edge transfer requires the full held-out evaluation")
    if args.activation_calibration == "feature_edge_anchored":
        if args.fixed_activation_bit not in {3, 4}:
            raise ValueError("Map-conditioned Feature-Edge requires fixed A3 or A4")
        if args.activation_calibration_batches != 32:
            raise ValueError("Map-conditioned Feature-Edge requires exactly 32 calibration images")
        if args.calibration_order != "balanced":
            raise ValueError("Map-conditioned Feature-Edge requires balanced calibration order")
        if not args.allocation_cache:
            raise ValueError("Map-conditioned Feature-Edge requires --allocation_cache")
        if not args.baseline_cache:
            raise ValueError("Map-conditioned Feature-Edge requires --baseline_cache")
        if args.protocol != "ptq_only":
            raise ValueError("Map-conditioned Feature-Edge requires --protocol ptq_only")
        if (
            args.split_seed != 42
            or args.calibration_seed not in {43, 44, 45}
            or args.fisher_mode != "bl_output_probe"
            or args.bit_options != [2, 3, 4, 5, 6, 7, 8]
            or abs(float(args.target_avg_bits) - float(args.fixed_activation_bit)) > 1e-12
            or args.allocation_mode != "true_marginal"
            or args.allocation_unit != "block"
            or args.allocation_solver != "dp"
            or not args.enforce_cost_monotonicity
            or args.cost_weight_quant_granularity != "per_tensor"
            or args.cost_include_bias_quant_error
            or args.protected_blocks
            or args.loss_probe_batches != 32
            or args.output_probe_aggregation != "mean"
        ):
            raise ValueError(
                "Map-conditioned Feature-Edge requires registered seed43/44/45 "
                "full-32 mean exact-AvgW output-probe protocol"
            )
        if args.max_eval_batches is not None:
            raise ValueError("Map-conditioned Feature-Edge requires the full held-out evaluation")
    if (
        args.bias_correction != "none"
        and args.activation_calibration != "feature_edge_anchored"
    ):
        raise ValueError(
            "Feature-Edge OOF bias correction requires map-conditioned Feature-Edge calibration"
        )
    if (
        args.bias_deployment_alpha is not None
        and args.bias_correction != "feature_edge_oof_mean"
    ):
        raise ValueError(
            "--bias_deployment_alpha requires --bias_correction feature_edge_oof_mean"
        )
    if not 0.0 <= args.output_probe_tail_boundary_quantile <= 1.0:
        raise ValueError("--output_probe_tail_boundary_quantile must be in [0, 1]")
    if args.output_probe_selection_batches < 0:
        raise ValueError("--output_probe_selection_batches must be non-negative")
    if args.output_probe_selection_batches >= args.loss_probe_batches:
        raise ValueError("--output_probe_selection_batches must be smaller than --loss_probe_batches")
    if args.output_probe_cv_folds < 0:
        raise ValueError("--output_probe_cv_folds must be non-negative")
    if args.output_probe_cv_folds == 1 or args.output_probe_cv_folds > args.loss_probe_batches:
        raise ValueError("--output_probe_cv_folds must be 0 or in [2, loss_probe_batches]")
    if args.output_probe_cv_folds > 0 and args.output_probe_selection_batches > 0:
        raise ValueError("Use either K-fold or hold-out output-probe selection, not both")
    if args.output_probe_selection_batches > 0 and (
        args.fisher_mode != "bl_output_probe" or args.allocation_unit != "block"
    ):
        raise ValueError("Cross-fit selection currently requires block bl_output_probe")
    if args.output_probe_cv_folds > 0 and (
        args.fisher_mode != "bl_output_probe" or args.allocation_unit != "block"
    ):
        raise ValueError("K-fold selection currently requires block bl_output_probe")
    if args.protected_bit_width is None:
        args.protected_bit_width = max(args.bit_options)
    if args.protected_bit_width not in args.bit_options:
        raise ValueError("--protected_bit_width must be one of --bit_options")
    if args.allocation_solver == "dp" and args.allocation_unit not in {"block", "linear"}:
        raise ValueError("--allocation_solver dp is currently only supported with --allocation_unit block/linear")
    if args.allocation_cache and args.allocation_unit != "block":
        raise ValueError("--allocation_cache currently requires --allocation_unit block")
    if args.allocation_unit == "block":
        num_blocks_for_budget = 12
        protected_set = set(args.protected_blocks or [])
        min_block_avg = (
            len(protected_set) * float(args.protected_bit_width)
            + (num_blocks_for_budget - len(protected_set)) * float(min(args.bit_options))
        ) / float(num_blocks_for_budget)
        if min_block_avg - args.target_avg_bits > 1e-9:
            raise ValueError(
                "Infeasible block allocation budget: "
                f"target_avg_bits={args.target_avg_bits} is below the minimum achievable "
                f"avg_bits={min_block_avg:.4f} with protected_blocks={sorted(protected_set)}, "
                f"protected_bit_width={args.protected_bit_width}, and min_bit={min(args.bit_options)}"
            )

    recovery_used, ft_used = resolve_quant_protocol(args)
    formal_ptq_validation = validate_formal_ptq_protocol(
        args, recovery_used=recovery_used, ft_used=ft_used
    )
    git_state = _git_state()
    if getattr(args, "formal_ptq", False) and not git_state["tree_clean"]:
        raise RuntimeError(
            "Formal PTQ requires a clean git worktree; dirty entries: "
            + ", ".join(git_state["status_porcelain"][:20])
        )
    locked_manifest_metadata = None
    locked_w3_program = (
        getattr(args, "formal_ptq", False)
        and args.fisher_mode
        in {
            "none",
            "output_mse_probe",
            "boundary_only_probe",
            "bl_displacement_probe",
            "bl_output_probe",
        }
        and args.fixed_activation_bit == 3
        and abs(float(args.target_avg_bits) - 3.0) <= 1e-12
        and args.bit_options == [2, 3, 4, 5, 6, 7, 8]
    )
    if locked_w3_program:
        locked_manifest_metadata = verify_paper_draw(args)
    set_seed(args.train_seed)
    label_assisted_importance_modes = {
        "bl",
        "bl_normalized",
        "bl_separable",
        "bl_logit_probe",
        "standard",
        "loss_probe",
    }
    if args.protocol == "ptq_only" and args.fisher_mode in label_assisted_importance_modes:
        print(
            "  WARNING: fisher_mode=%s uses GT masks or segmentation losses for importance; "
            "treat as label-assisted ablation, not label-free PTQ main." % args.fisher_mode
        )

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    pi_r = np.asarray(args.pi_r, dtype=np.float64); pi_r /= pi_r.sum()

    print("="*60)
    print("BL Fisher + Marginal Allocation Quantization")
    print(f"  Fisher mode: {args.fisher_mode}")
    print(f"  Allocation mode: {args.allocation_mode}")
    print(f"  Allocation unit: {args.allocation_unit}")
    print(f"  Allocation solver: {args.allocation_solver}")
    print(f"  Bit options: {args.bit_options}, Target weight avg: {args.target_avg_bits}")
    print(f"  W/A policy: {'mixed-W/fixed-A' if args.fixed_activation_bit is not None else 'coupled mixed-WA'}, fixed_activation_bit={args.fixed_activation_bit}")
    print(f"  Probe activation policy: {args.probe_activation_policy}, fixed_probe_bit={probe_activation_bit}")
    print(
        f"  Activation calibration: {args.activation_calibration}, "
        f"batches={args.activation_calibration_batches}, "
        f"percentile={args.activation_percentile}, "
        f"aggregation={args.activation_stat_aggregation}"
    )
    print(f"  Bias correction: {args.bias_correction}")
    print(f"  Protected blocks: {args.protected_blocks}, protected_bit_width={args.protected_bit_width}")
    print(f"  Protocol: {args.protocol}, recovery_used={recovery_used}, full_ft_used={ft_used}")
    print(f"  Recovery: {args.recovery_steps} steps, FT: {args.ft_epochs} epochs, boundary_freq_gamma={args.boundary_freq_gamma}")
    print(f"  Batch sizes: cal={args.cal_bs} recovery={args.recovery_bs} ft={args.ft_bs} eval={args.eval_bs}")
    print(
        f"  Seed: {args.seed}, split_seed={args.split_seed}, train_seed={args.train_seed}, "
        f"calibration_seed={args.calibration_seed}, calibration_order={args.calibration_order}, "
        f"select_best_by={args.select_best_by}"
    )
    print(f"  Eval empty_cache: {args.eval_empty_cache}")
    if args.baseline_cache:
        print(f"  Baseline cache: {args.baseline_cache}")
    elif args.skip_baseline_eval:
        print("  Baseline eval: skipped")
    if args.max_ft_batches is not None or args.max_eval_batches is not None:
        print(f"  DEBUG limits: max_ft_batches={args.max_ft_batches}, max_eval_batches={args.max_eval_batches}")
    print("="*60)

    print("\n[1/7] Loading model & data ...")
    model = sam_model_registry["vit_b"](checkpoint=args.medsam_ckpt).to(device).eval()
    per_ds_cal, per_ds_test, combined_cal, combined_cal_loader, train_loader = build_loaders(
        args.data_roots, args.dataset_names, args.cal_sizes,
        args.cal_bs, args.ft_bs, args.eval_bs, args.recovery_bs,
        args.split_seed, args.train_seed, args.nw,
        calibration_seed=args.calibration_seed,
        calibration_order=args.calibration_order)
    current_fingerprint = split_fingerprint(
        args.data_roots,
        args.dataset_names,
        args.cal_sizes,
        args.split_seed,
        calibration_seed=args.calibration_seed,
    )
    if args.activation_calibration in {"feature_edge_frozen", "feature_edge_anchored"}:
        heldout_samples = sum(len(loader.dataset) for loader in per_ds_test)
        evaluation_runtime = get_evaluation_runtime()
        sample_limits = evaluation_runtime.get('sample_limits_per_dataset')
        expected_samples = (
            sum(min(int(limit), int(loader.eval_metadata['evaluation_population_count']))
                for limit, loader in zip(sample_limits, per_ds_test))
            if sample_limits is not None
            else 398 if evaluation_runtime['scope'] == 'heldout_20pct'
            else sum(
                metadata['total'] - metadata['excluded_calibration_count']
                for metadata in (
                    getattr(loader, 'eval_metadata') for loader in per_ds_test
                )
            )
        )
        if heldout_samples != expected_samples:
            raise RuntimeError(
                f'Feature-Edge evaluation count mismatch: '
                f'{heldout_samples} != {expected_samples}'
            )

    activation_thresholds = None
    feature_edge_cache = None
    feature_edge_calibration_metadata = None
    bias_correction_metadata = {
        "method": "none",
        "label_free": True,
        "gt_mask_accessed": False,
        "bbox_accessed": False,
        "data_budget_images": 0,
        "forward_passes": 0,
        "backward_passes": 0,
    }
    activation_calibration_metadata = {
        "method": "none",
        "protocol_label": "uncalibrated-A4",
        "label_free": True,
        "gt_mask_accessed": False,
        "batch_fields_accessed": [],
        "batches": 0,
        "samples": 0,
        "forward_passes": 0,
        "backward_passes": 0,
        "deployment_applied": False,
        "probe_consistent": False,
    }
    if args.activation_calibration == "fp32_percentile":
        print("  Collecting label-free FP32 activation thresholds ...")
        activation_thresholds, activation_calibration_metadata = (
            collect_activation_thresholds(
                model,
                combined_cal_loader,
                device,
                max_batches=min(
                    args.activation_calibration_batches,
                    len(combined_cal_loader),
                ),
                percentile=args.activation_percentile,
                aggregation=args.activation_stat_aggregation,
                expected_modules=48,
            )
        )
        activation_calibration_metadata["data_budget_images"] = int(
            activation_calibration_metadata["samples"]
        )
        activation_calibration_metadata["probe_consistent"] = True
        summary = activation_calibration_metadata["threshold_summary"]
        print(
            "  Activation thresholds: "
            f"count={activation_calibration_metadata['module_count']} "
            f"min={summary['min']:.6f} median={summary['median']:.6f} "
            f"max={summary['max']:.6f}"
        )
    elif args.activation_calibration == "feature_edge_anchored":
        print("  Caching label-free FP32 features for map-conditioned Feature-Edge ...")
        from pilot_dual.feature_edge_anchored_clipping import (
            collect_feature_edge_cache,
            run_feature_edge_oof_selection,
        )
        from pilot_dual.brevitas_mse_scale_search import (
            build_image_only_calibration_loader,
        )

        image_only_loader, feature_edge_calibration_metadata = (
            build_image_only_calibration_loader(
                args.data_roots,
                args.cal_sizes,
                args.split_seed,
                args.calibration_seed,
                args.activation_calibration_batches,
                num_workers=args.nw,
            )
        )
        if len(image_only_loader.dataset) != 32:
            raise RuntimeError("Map-conditioned Feature-Edge budget is not exactly 32 images")
        expected_feature_edge_domain_counts = [
            sum(index % len(args.dataset_names) == domain for index in range(32))
            for domain in range(len(args.dataset_names))
        ]
        if (
            feature_edge_calibration_metadata["domain_counts"]
            != expected_feature_edge_domain_counts
        ):
            raise RuntimeError(
                "Map-conditioned Feature-Edge calibration counts do not match "
                f"the balanced prefix: {expected_feature_edge_domain_counts}"
            )
        feature_edge_cache = collect_feature_edge_cache(
            model.image_encoder,
            image_only_loader,
            device,
            max_samples=32,
            expected_modules=48,
        )
        feature_edge_calibration_metadata["case_ids"] = feature_edge_cache["case_ids"]
        activation_calibration_metadata = {
            "method": "feature_edge_anchored_clipping_pending_map_conditioned_selection",
            "protocol_label": (
                f"feature-edge-map-conditioned-A{int(args.fixed_activation_bit)}"
            ),
            "label_free": True,
            "gt_mask_accessed": False,
            "bbox_accessed": False,
            "batch_fields_accessed": ["image", "case_id", "source_index"],
            "batches": 32,
            "samples": 32,
            "forward_passes": feature_edge_cache["metadata"]["fp32_forward_passes"],
            "backward_passes": 0,
            "deployment_applied": False,
            "probe_consistent": False,
            "map_conditioned": True,
            "selection_model": "deployed_mixed_bit_encoder",
            "image_only_calibration": feature_edge_calibration_metadata,
            "cache": feature_edge_cache["metadata"],
        }
    elif args.activation_calibration == "feature_edge_frozen":
        registered_roots = [
            "data/Kvasir-SEG",
            "data/CVC-ColonDB",
            "data/CVC-ClinicDB",
        ]
        if (
            [os.path.realpath(path) for path in args.data_roots]
            != [os.path.realpath(path) for path in registered_roots]
            or args.dataset_names != ["Kvasir", "ColonDB", "ClinicDB"]
            or args.cal_sizes != [64, 38, 26]
            or args.split_seed != 42
            or args.calibration_seed != 43
            or args.calibration_order != "balanced"
        ):
            raise ValueError("Frozen Feature-Edge transfer requires the registered split")
        with open(args.activation_threshold_source, "rb") as handle:
            feature_edge_source_bytes = handle.read()
        feature_edge_source = json.loads(feature_edge_source_bytes.decode("utf-8"))
        feature_edge_source_sha256 = hashlib.sha256(feature_edge_source_bytes).hexdigest()
        source_calibration = feature_edge_source.get("activation_calibration", {})
        source_final = feature_edge_source.get("final", {})
        source_minimum_gate = (
            float(source_final.get("mean_dice", -1.0)) >= 0.895296
            and float(source_final.get("mean_boundary_f1", -1.0)) >= 0.418761
            and float(source_final.get("mean_hd95", float("inf"))) <= 29.3292
        )
        source_feasibility_gate = (
            float(source_final.get("mean_dice", -1.0)) >= 0.905
            and float(source_final.get("mean_boundary_f1", -1.0)) >= 0.430
        )
        if (
            source_calibration.get("method") != "feature_edge_anchored_clipping"
            or int(feature_edge_source.get("weight_bit", -1)) != 8
            or int(feature_edge_source.get("activation_bit", -1)) != 4
            or feature_edge_source.get("protocol") != "ptq_only"
            or not feature_edge_source.get("ptq_only", False)
            or feature_edge_source.get("recovery_used", True)
            or feature_edge_source.get("full_finetune_used", True)
            or not calibration_fingerprint_matches(
                feature_edge_source.get('split_fingerprint'), current_fingerprint
            )
            or not source_minimum_gate
            or not source_feasibility_gate
        ):
            raise ValueError("Frozen Feature-Edge source is not the passing strict W8A4 gate")
        activation_thresholds = source_calibration.get("selected_thresholds")
        if not isinstance(activation_thresholds, dict) or len(activation_thresholds) != 48:
            raise ValueError("Frozen Feature-Edge source must provide 48 thresholds")
        activation_calibration_metadata = {
            "method": "feature_edge_anchored_clipping_frozen_map_transfer",
            "protocol_label": "feature-edge-anchored-frozen-A4",
            "label_free": True,
            "gt_mask_accessed": False,
            "batch_fields_accessed": [],
            "batches": 0,
            "samples": 0,
            "forward_passes": 0,
            "backward_passes": 0,
            "deployment_applied": False,
            "probe_consistent": False,
            "threshold_source": os.path.abspath(args.activation_threshold_source),
            "threshold_source_sha256": feature_edge_source_sha256,
            "source_selected": source_calibration.get("selected"),
        }
    activation_label = (
        f"A{args.fixed_activation_bit}"
        if args.fixed_activation_bit is not None
        else "coupled-A"
    )
    if args.activation_calibration == "feature_edge_frozen":
        activation_calibration_metadata["protocol_label"] = (
            "feature-edge-anchored-frozen-A4"
        )
    elif args.activation_calibration == "feature_edge_anchored":
        activation_calibration_metadata["protocol_label"] = (
            "feature-edge-map-conditioned-A4"
        )
    else:
        activation_calibration_metadata["protocol_label"] = (
            f"fp32-percentile-calibrated-{activation_label}"
            if activation_thresholds is not None
            else f"uncalibrated-{activation_label}"
        )

    print("\n[2/7] Baseline ...")
    same_threshold_baseline_digest = None
    if args.baseline_cache:
        baseline_all = load_cached_baseline(args.baseline_cache)
        baseline = baseline_all["macro"]
        if args.activation_calibration == "feature_edge_frozen" and not args.allocation_cache:
            with open(args.baseline_cache, "r", encoding="utf-8") as handle:
                baseline_source = json.load(handle)
            baseline_activation = baseline_source.get("activation_calibration", {})
            baseline_thresholds = baseline_activation.get("source_thresholds")
            threshold_maps_match = (
                isinstance(baseline_thresholds, dict)
                and set(baseline_thresholds) == set(activation_thresholds)
                and max(
                    abs(float(baseline_thresholds[name]) - float(activation_thresholds[name]))
                    for name in activation_thresholds
                ) <= 1e-9
            )
            if (
                baseline_source.get("method") != "Uniform PTQ W4A4 + Frozen Feature-Edge A4"
                or int(baseline_source.get("weight_bit", -1)) != 4
                or int(baseline_source.get("activation_bit", -1)) != 4
                or baseline_source.get("protocol") != "ptq_only"
                or baseline_activation.get("method") != "feature_edge_anchored_clipping_frozen_transfer"
                or not calibration_fingerprint_matches(
                    baseline_source.get("split_fingerprint"), current_fingerprint
                )
                or float(baseline_activation.get("source_selected", {}).get("rho", -1.0)) != 0.5
                or not threshold_maps_match
            ):
                raise ValueError(
                    "AC-JBL-Core baseline cache must be the registered same-threshold Uniform W4A4 result"
                )
            canonical_thresholds = json.dumps(
                activation_thresholds, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            same_threshold_baseline_digest = hashlib.sha256(
                canonical_thresholds
            ).hexdigest()
            baseline_all = {
                "macro": baseline_source["final"],
                "per_dataset": baseline_source["final_per_dataset"],
                "per_case": baseline_source.get("final_per_case"),
            }
            baseline = baseline_all["macro"]
        print("  Loaded cached baseline metrics")
        print(f"  Dice={baseline['mean_dice']:.4f} BF1={baseline['mean_boundary_f1']:.4f} HD95={baseline['mean_hd95']:.1f}")
    elif args.skip_baseline_eval:
        baseline_all = {"macro": None, "per_dataset": None, "per_case": None}
        baseline = None
        print("  Skipped baseline eval")
    else:
        baseline_all = eval_all(
            model, per_ds_test, args.dataset_names, device,
            max_batches=args.max_eval_batches, empty_cache=args.eval_empty_cache,
            evaluation_id='baseline')
        baseline = baseline_all["macro"]
        print(f"  Dice={baseline['mean_dice']:.4f} BF1={baseline['mean_boundary_f1']:.4f} HD95={baseline['mean_hd95']:.1f}")

    cached_head_bits = None
    cached_neuron_bits = None
    cached_result = None
    if args.allocation_cache:
        with open(args.allocation_cache, "r", encoding="utf-8") as f:
            cached_result = json.load(f)
        if args.activation_calibration in {"feature_edge_frozen", "feature_edge_anchored"}:
            cached_output_probe = cached_result.get("output_probe", {})
            if (
                cached_result.get("allocation_unit") != "block"
                or cached_result.get("allocation_mode") != "true_marginal"
                or cached_result.get("allocation_solver") != "dp"
                or cached_result.get("fisher_mode") != "bl_output_probe"
                or int(cached_result.get("fixed_activation_bit", -1))
                != int(args.fixed_activation_bit)
                or int(cached_result.get("split_seed", -1)) != 42
                or int(cached_result.get("calibration_seed", -1))
                != int(args.calibration_seed)
                or cached_result.get("calibration_order") != "balanced"
                or not calibration_fingerprint_matches(
                    cached_result.get('split_fingerprint'), current_fingerprint
                )
                or cached_result.get("protected_blocks")
                or int(cached_result.get("loss_probe_batches", -1)) != 32
                or cached_output_probe.get("aggregation") != "mean"
                or cached_output_probe.get("crossfit_selection") is not None
                or cached_result.get("bit_options") != [2, 3, 4, 5, 6, 7, 8]
            ):
                raise ValueError("Feature-Edge requires the fair full-32 exact-AvgW cache")
        cached_map = cached_result.get("bitwidth_map")
        if not isinstance(cached_map, dict):
            raise ValueError(f"Missing block bitwidth_map in allocation cache: {args.allocation_cache}")
        try:
            cached_head_bits = np.asarray(
                [int(cached_map[str(i)]["attn"]) for i in range(12)], dtype=np.int64)
            cached_neuron_bits = np.asarray(
                [int(cached_map[str(i)]["mlp"]) for i in range(12)], dtype=np.int64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid block bitwidth_map in allocation cache: {args.allocation_cache}") from exc
        if args.activation_calibration in {"feature_edge_frozen", "feature_edge_anchored"}:
            pp_attn_cache = 12 * (4 * 64 * 768)
            pp_mlp_cache = 3072 * (2 * 768 + 1)
            recomputed_avg_bits = float(
                (
                    cached_head_bits.astype(np.float64).sum() * pp_attn_cache
                    + cached_neuron_bits.astype(np.float64).sum() * pp_mlp_cache
                )
                / (12 * (pp_attn_cache + pp_mlp_cache))
            )
            if abs(recomputed_avg_bits - float(args.target_avg_bits)) > 1e-3:
                raise ValueError(
                    "Feature-Edge allocation map does not match the requested AvgW: "
                    f"{recomputed_avg_bits} vs {args.target_avg_bits}"
                )
            if abs(recomputed_avg_bits - float(cached_result.get("avg_bits", -1.0))) > 1e-6:
                raise ValueError("Allocation cache avg_bits does not match its bit map")
        cached_bits = set(cached_head_bits.tolist() + cached_neuron_bits.tolist())
        unsupported_bits = cached_bits.difference(args.bit_options)
        if unsupported_bits:
            raise ValueError(
                f"Allocation cache uses bits not present in --bit_options: {sorted(unsupported_bits)}"
            )
        print(f"  Loaded cached block allocation: {args.allocation_cache}")

    print("\n[3/7] Fisher / importance ...")
    separable_fisher_metadata = None
    domain_fishers = None
    activation_conditioned_fisher_metadata = {"enabled": False}
    fisher_trainable_parameter_names = None
    if args.activation_calibration == "feature_edge_frozen" and not args.allocation_cache:
        if args.fisher_mode not in {"bl", "bl_normalized", "bl_separable", "standard"}:
            raise ValueError(
                "AC-JBL-Core requires a gradient-based Core Fisher mode"
            )
        print("  Building frozen Feature-Edge all-W4/A4 Fisher anchor ...")
        (
            model,
            fisher_trainable_parameter_names,
            activation_conditioned_fisher_metadata,
        ) = prepare_activation_conditioned_fisher_anchor(
            model,
            activation_thresholds,
            anchor_weight_bit=4,
            activation_bit=args.fixed_activation_bit,
        )
        activation_conditioned_fisher_metadata.update({
            "threshold_source": os.path.abspath(args.activation_threshold_source),
            "threshold_source_sha256": feature_edge_source_sha256,
            "same_threshold_uniform_w4_threshold_map_sha256": same_threshold_baseline_digest,
            "importance_uses_gt_mask": True,
            "importance_uses_gt_bbox": True,
            "label_free": False,
        })
        activation_calibration_metadata["fisher_anchor"] = (
            activation_conditioned_fisher_metadata
        )
    if args.allocation_cache:
        print("  Skipped importance estimation because cached block allocation is active.")
        fisher = None
    elif args.fisher_mode in {
        "none",
        "loss_probe",
        "bl_output_probe",
        "bl_recon_probe",
        "output_mse_probe",
        "boundary_only_probe",
        "bl_displacement_probe",
    }:
        if args.fisher_mode in {"loss_probe", "bl_recon_probe"} and args.allocation_unit != "block":
            raise ValueError("fisher_mode=loss_probe/bl_recon_probe is only supported with --allocation_unit block")
        if args.fisher_mode == "bl_output_probe" and args.allocation_unit not in {"block", "linear"}:
            raise ValueError("fisher_mode=bl_output_probe is only supported with --allocation_unit block/linear")
        if args.fisher_mode in displacement_modes and args.allocation_unit != "block":
            raise ValueError(
                "Boundary-displacement score modes require --allocation_unit block"
            )
        print(f"  Using {args.fisher_mode} importance; no Fisher tensor pass.")
        fisher = None
    elif args.fisher_mode == "bl_separable":
        component_weights = {
            "base_bce": args.normalized_bl_base_weight,
            "boundary_bce": args.normalized_bl_boundary_weight,
            "dice": args.normalized_bl_dice_weight,
        }
        domain_fishers = []
        domain_component_traces = []
        for domain_index, loader in enumerate(per_ds_cal):
            components = {}
            for component_name, coefficients in {
                "base_bce": (1.0, 0.0, 0.0),
                "boundary_bce": (0.0, 1.0, 0.0),
                "dice": (0.0, 0.0, 1.0),
            }.items():
                if component_weights[component_name] == 0.0:
                    continue
                base_coefficient, boundary_coefficient, dice_coefficient = coefficients
                print(f"  Domain {domain_index}: estimating {component_name} Fisher")
                components[component_name] = compute_fisher(
                    model,
                    loader,
                    device,
                    mode="bl_normalized",
                    normalized_bl_base_weight=base_coefficient,
                    normalized_bl_boundary_weight=boundary_coefficient,
                    normalized_bl_dice_weight=dice_coefficient,
                    normalized_bl_boundary_source=args.normalized_bl_boundary_source,
                    trainable_parameter_names=fisher_trainable_parameter_names,
                )
            domain_fisher, traces = combine_normalized_fisher_components(
                components, component_weights
            )
            domain_fishers.append(domain_fisher)
            domain_component_traces.append(traces)
        fisher = sum_fisher(domain_fishers, pi_r)
        separable_fisher_metadata = {
            "component_weights": component_weights,
            "normalization": "unit_trace_per_component_per_domain",
            "gradient_cross_terms": False,
            "raw_component_traces_by_domain": domain_component_traces,
        }
    else:
        fl = [
            compute_fisher(
                model,
                loader,
                device,
                mode=args.fisher_mode,
                normalized_bl_base_weight=args.normalized_bl_base_weight,
                normalized_bl_boundary_weight=args.normalized_bl_boundary_weight,
                normalized_bl_dice_weight=args.normalized_bl_dice_weight,
                normalized_bl_boundary_source=args.normalized_bl_boundary_source,
                trainable_parameter_names=fisher_trainable_parameter_names,
            )
            for loader in per_ds_cal
        ]
        domain_fishers = fl
        fisher = sum_fisher(fl, pi_r)

    if activation_conditioned_fisher_metadata["enabled"]:
        controlled_parameters = controlled_weight_parameters(model.image_encoder)
        domain_validations = [
            validate_controlled_fisher(domain_fisher, controlled_parameters)
            for domain_fisher in domain_fishers
        ]
        activation_conditioned_fisher_metadata["fisher_validation"] = {
            "combined": validate_controlled_fisher(fisher, controlled_parameters),
            "per_domain": domain_validations,
        }
        activation_conditioned_fisher_metadata["post_fisher_freeze_check"] = (
            verify_activation_thresholds_frozen(
                model, activation_thresholds, expected_modules=48
            )
        )
        activation_calibration_metadata["fisher_anchor"] = (
            activation_conditioned_fisher_metadata
        )

    print("\n[4/7] Computing quantization-aware scores ...")
    block_cost_mode = None
    unit_param_counts = None
    unit_names = None
    crossfit_selection_metadata = None
    boundary_displacement_metadata = None
    probe_integrity_metadata = None
    allocation_metadata = None
    if args.allocation_cache:
        block_cost_mode = "cached_bitwidth_map"
        head_costs, mlp_costs = None, None
        head_scores, mlp_scores = None, None
        if args.fisher_mode in displacement_modes:
            boundary_displacement_metadata = cached_displacement_metadata(
                cached_result, args.fisher_mode
            )
            probe_integrity_metadata = copy.deepcopy(
                boundary_displacement_metadata.get("probe_integrity")
            )
        print("  Skipped score computation because cached block allocation is active.")
    elif args.allocation_unit == "block":
        if args.allocation_mode != "true_marginal":
            raise ValueError("--allocation_unit block requires --allocation_mode true_marginal")
        if args.fisher_mode in displacement_modes:
            block_cost_mode = (
                f"{args.fisher_mode}_{args.loss_probe_batches}_batches_"
                "temporary_brevitas_a3"
            )
            head_costs, mlp_costs, boundary_displacement_metadata = (
                compute_block_displacement_costs(
                    model,
                    combined_cal_loader,
                    device,
                    args.bit_options,
                    mode=args.fisher_mode,
                    max_batches=args.loss_probe_batches,
                    num_blocks=12,
                    boundary_source=args.boundary_source,
                    boundary_band_radius=args.boundary_band_radius,
                    slope_floor_quantile=args.slope_floor_quantile,
                    slope_operator=args.slope_operator,
                    slope_min=args.slope_min,
                    empty_boundary_fallback=args.empty_boundary_fallback,
                    activation_bit=probe_activation_bit,
                    activation_thresholds=activation_thresholds,
                    return_metadata=True,
                )
            )
            probe_integrity_metadata = boundary_displacement_metadata[
                "probe_integrity"
            ]
        elif args.fisher_mode == "loss_probe":
            block_cost_mode = f"loss_probe_{args.loss_probe_batches}_batches"
            head_costs, mlp_costs = compute_block_loss_probe_costs(
                model, combined_cal_loader, device, args.bit_options,
                max_batches=args.loss_probe_batches, num_blocks=12)
        elif args.fisher_mode == "bl_output_probe":
            if args.output_probe_cv_folds > 0:
                if args.protected_blocks:
                    raise ValueError("K-fold output probe requires no protected blocks")
                block_cost_mode = (
                    f"bl_output_probe_{args.output_probe_cv_folds}fold_"
                    f"refit{args.loss_probe_batches}"
                )
                head_costs, mlp_costs, crossfit_selection_metadata = (
                    compute_block_bl_output_probe_kfold_costs(
                        model,
                        combined_cal_loader,
                        device,
                        args.bit_options,
                        args.target_avg_bits,
                        total_batches=args.loss_probe_batches,
                        cv_folds=args.output_probe_cv_folds,
                        candidate_aggregations=args.output_probe_candidate_aggregations,
                        num_blocks=12,
                        boundary_weight=args.output_probe_boundary_weight,
                        mask_weight=args.output_probe_mask_weight,
                        threshold=args.output_probe_threshold,
                        trim_q=args.output_probe_trim_q,
                        activation_bit=probe_activation_bit,
                        aggregation_groups=(len(args.dataset_names) if args.calibration_order == "balanced" else 1),
                        tail_boundary_weight=args.output_probe_tail_boundary_weight,
                        tail_boundary_quantile=args.output_probe_tail_boundary_quantile,
                        activation_thresholds=activation_thresholds,
                    )
                )
            elif args.output_probe_selection_batches > 0:
                if args.protected_blocks:
                    raise ValueError("Cross-fit output probe requires no protected blocks")
                block_cost_mode = (
                    f"bl_output_probe_crossfit_"
                    f"{args.loss_probe_batches - args.output_probe_selection_batches}_estimate_"
                    f"{args.output_probe_selection_batches}_select"
                )
                head_costs, mlp_costs, crossfit_selection_metadata = (
                    compute_block_bl_output_probe_crossfit_costs(
                        model,
                        combined_cal_loader,
                        device,
                        args.bit_options,
                        args.target_avg_bits,
                        total_batches=args.loss_probe_batches,
                        selection_batches=args.output_probe_selection_batches,
                        candidate_aggregations=args.output_probe_candidate_aggregations,
                        num_blocks=12,
                        boundary_weight=args.output_probe_boundary_weight,
                        mask_weight=args.output_probe_mask_weight,
                        threshold=args.output_probe_threshold,
                        trim_q=args.output_probe_trim_q,
                        activation_bit=probe_activation_bit,
                        aggregation_groups=(len(args.dataset_names) if args.calibration_order == "balanced" else 1),
                        tail_boundary_weight=args.output_probe_tail_boundary_weight,
                        tail_boundary_quantile=args.output_probe_tail_boundary_quantile,
                        activation_thresholds=activation_thresholds,
                    )
                )
            else:
                block_cost_mode = f"bl_output_probe_pseudo_boundary_{args.loss_probe_batches}_batches"
                output_probe_integrity = None
                head_costs, mlp_costs, output_probe_integrity = (
                    compute_block_bl_output_probe_costs(
                        model, combined_cal_loader, device, args.bit_options,
                        max_batches=args.loss_probe_batches, num_blocks=12,
                        boundary_weight=args.output_probe_boundary_weight,
                        mask_weight=args.output_probe_mask_weight,
                        threshold=args.output_probe_threshold,
                        aggregation=args.output_probe_aggregation,
                        trim_q=args.output_probe_trim_q,
                        activation_bit=probe_activation_bit,
                        tail_boundary_weight=args.output_probe_tail_boundary_weight,
                        tail_boundary_quantile=args.output_probe_tail_boundary_quantile,
                        aggregation_groups=(len(args.dataset_names) if args.calibration_order == "balanced" else 1),
                        activation_thresholds=activation_thresholds,
                        return_metadata=True,
                    )
                )
                probe_integrity_metadata = output_probe_integrity[
                    "probe_integrity"
                ]
        elif args.fisher_mode == "bl_recon_probe":
            block_cost_mode = (
                f"bl_recon_probe_ref{args.output_probe_reference_bit}_"
                f"local{args.local_recon_batches}_full{args.loss_probe_batches}_batches"
            )
            head_costs, mlp_costs = compute_block_bl_recon_probe_costs(
                model, combined_cal_loader, device, args.bit_options,
                max_batches=args.loss_probe_batches, local_batches=args.local_recon_batches,
                num_blocks=12, boundary_weight=args.output_probe_boundary_weight,
                mask_weight=args.output_probe_mask_weight, threshold=args.output_probe_threshold,
                reference_bit=args.output_probe_reference_bit,
                aggregation=args.output_probe_aggregation, trim_q=args.output_probe_trim_q,
                activation_bit=probe_activation_bit,
                activation_thresholds=activation_thresholds)
        else:
            block_cost_mode = (
                "quant_error_only" if args.fisher_mode == "none"
                else f"{args.fisher_mode}_fisher_quant_error"
            )
            block_cost_mode += (
                f"_{args.cost_weight_quant_granularity}_weight_"
                f"{'with' if args.cost_include_bias_quant_error else 'without'}_bias_error"
            )
            head_costs, mlp_costs = compute_block_cost_tables(
                model,
                fisher,
                args.bit_options,
                num_blocks=12,
                num_heads=12,
                weight_quant_granularity=args.cost_weight_quant_granularity,
                include_bias_quant_error=args.cost_include_bias_quant_error,
            )
        head_scores, mlp_scores = None, None
    elif args.allocation_unit == "linear":
        if args.allocation_mode != "true_marginal":
            raise ValueError("--allocation_unit linear requires --allocation_mode true_marginal")
        if args.fisher_mode in {"loss_probe", "bl_recon_probe"}:
            raise ValueError("fisher_mode=loss_probe/bl_recon_probe is only supported with --allocation_unit block")
        if args.fisher_mode == "bl_output_probe":
            block_cost_mode = f"linear_bl_output_probe_pseudo_boundary_{args.loss_probe_batches}_batches"
            head_costs, unit_param_counts, unit_names = compute_linear_bl_output_probe_costs(
                model, combined_cal_loader, device, args.bit_options,
                max_batches=args.loss_probe_batches, num_blocks=12,
                boundary_weight=args.output_probe_boundary_weight,
                mask_weight=args.output_probe_mask_weight,
                threshold=args.output_probe_threshold,
                aggregation=args.output_probe_aggregation,
                trim_q=args.output_probe_trim_q,
                activation_bit=probe_activation_bit,
                tail_boundary_weight=args.output_probe_tail_boundary_weight,
                tail_boundary_quantile=args.output_probe_tail_boundary_quantile,
                aggregation_groups=(len(args.dataset_names) if args.calibration_order == "balanced" else 1),
                activation_thresholds=activation_thresholds)
        else:
            block_cost_mode = "linear_quant_error_only" if args.fisher_mode == "none" else f"linear_{args.fisher_mode}_fisher_quant_error"
            head_costs, unit_param_counts, unit_names = compute_linear_cost_tables(
                model, fisher, args.bit_options, num_blocks=12)
        mlp_costs = None
        head_scores, mlp_scores = None, None
    elif args.allocation_mode == "true_marginal" or args.fisher_mode == "none":
        block_cost_mode = None
        head_costs, mlp_costs = compute_cost_tables(
            model, fisher, args.bit_options, num_blocks=12, num_heads=12)
        head_scores, mlp_scores = legacy_scores_from_costs(head_costs, mlp_costs, args.bit_options)
    else:
        head_costs, mlp_costs = None, None
        head_scores, mlp_scores = compute_scores(
            model, fisher, args.bit_options, num_blocks=12, num_heads=12)

    raw_head_costs = None if head_costs is None else np.asarray(head_costs).copy()
    raw_mlp_costs = None if mlp_costs is None else np.asarray(mlp_costs).copy()
    cost_monotonicity_before = None
    cost_monotonicity_after = None
    if args.allocation_unit == "block" and head_costs is not None and mlp_costs is not None:
        cost_monotonicity_before = cost_monotonicity_diagnostics(
            [("attn", head_costs), ("mlp", mlp_costs)], args.bit_options)
        print(
            "  Cost monotonicity before allocation: "
            f"units_with_violation={cost_monotonicity_before['units_with_violation']}/"
            f"{cost_monotonicity_before['total_units']}, "
            f"violation_edges={cost_monotonicity_before['violation_edges']}, "
            f"max_violation={cost_monotonicity_before['max_violation']:.6e}"
        )
        if args.enforce_cost_monotonicity:
            head_costs = enforce_nonincreasing_costs(head_costs)
            mlp_costs = enforce_nonincreasing_costs(mlp_costs)
            cost_monotonicity_after = cost_monotonicity_diagnostics(
                [("attn", head_costs), ("mlp", mlp_costs)], args.bit_options)
            print(
                "  Applied cost monotonic envelope: "
                f"units_with_violation={cost_monotonicity_after['units_with_violation']}/"
                f"{cost_monotonicity_after['total_units']}, "
                f"violation_edges={cost_monotonicity_after['violation_edges']}"
            )
    elif args.allocation_unit == "linear" and head_costs is not None:
        cost_monotonicity_before = cost_monotonicity_diagnostics(
            [("linear", head_costs)], args.bit_options, unit_names=unit_names)
        print(
            "  Cost monotonicity before allocation: "
            f"units_with_violation={cost_monotonicity_before['units_with_violation']}/"
            f"{cost_monotonicity_before['total_units']}, "
            f"violation_edges={cost_monotonicity_before['violation_edges']}, "
            f"max_violation={cost_monotonicity_before['max_violation']:.6e}"
        )
        if args.enforce_cost_monotonicity:
            head_costs = enforce_nonincreasing_costs(head_costs)
            cost_monotonicity_after = cost_monotonicity_diagnostics(
                [("linear", head_costs)], args.bit_options, unit_names=unit_names)
            print(
                "  Applied cost monotonic envelope: "
                f"units_with_violation={cost_monotonicity_after['units_with_violation']}/"
                f"{cost_monotonicity_after['total_units']}, "
                f"violation_edges={cost_monotonicity_after['violation_edges']}"
            )

    cost_table_payload_raw = make_cost_table_payload(
        args.allocation_unit,
        raw_head_costs,
        raw_mlp_costs,
        unit_names=unit_names,
    ) if args.save_cost_tables and raw_head_costs is not None else None
    cost_table_payload = make_cost_table_payload(
        args.allocation_unit, head_costs, mlp_costs, unit_names=unit_names
    ) if args.save_cost_tables and head_costs is not None else None

    if activation_conditioned_fisher_metadata["enabled"]:
        domain_maps = []
        for domain_index, domain_fisher in enumerate(domain_fishers):
            domain_attn_costs, domain_mlp_costs = compute_block_cost_tables(
                model,
                domain_fisher,
                args.bit_options,
                num_blocks=12,
                num_heads=12,
                weight_quant_granularity=args.cost_weight_quant_granularity,
                include_bias_quant_error=args.cost_include_bias_quant_error,
            )
            if args.enforce_cost_monotonicity:
                domain_attn_costs = enforce_nonincreasing_costs(domain_attn_costs)
                domain_mlp_costs = enforce_nonincreasing_costs(domain_mlp_costs)
            domain_attn_bits, domain_mlp_bits = dp_block_allocation(
                model,
                domain_attn_costs,
                domain_mlp_costs,
                args.bit_options,
                args.target_avg_bits,
                protected=args.protected_blocks,
                protected_bit=args.protected_bit_width,
            )
            domain_maps.append({
                "domain_index": int(domain_index),
                "attn": domain_attn_bits.astype(int).tolist(),
                "mlp": domain_mlp_bits.astype(int).tolist(),
            })
        all_domain_vectors = [
            row["attn"] + row["mlp"] for row in domain_maps
        ]
        agreement_count = sum(
            len({vector[index] for vector in all_domain_vectors}) == 1
            for index in range(24)
        )
        activation_conditioned_fisher_metadata["domain_map_agreement"] = {
            "definition": "all_three_domain_maps_choose_the_same_bit",
            "agreement_count": int(agreement_count),
            "total_units": 24,
            "threshold": 18,
            "passed": bool(agreement_count >= 18),
            "domain_maps": domain_maps,
        }
        if agreement_count < 18:
            raise RuntimeError(
                f"AC-JBL-Core domain map agreement gate failed: {agreement_count}/24 < 18/24"
            )

    print("\n[5/7] Marginal allocation ...")
    if args.allocation_cache:
        head_bits = cached_head_bits
        neuron_bits = cached_neuron_bits
        print("  Reusing cached block bitwidth map.")
    elif args.allocation_unit == "block":
        if args.allocation_solver == "dp":
            head_bits, neuron_bits, allocation_metadata = dp_block_allocation(
                model, head_costs, mlp_costs, args.bit_options, args.target_avg_bits,
                protected=args.protected_blocks,
                protected_bit=args.protected_bit_width,
                return_metadata=True,
            )
        else:
            head_bits, neuron_bits = true_marginal_block_allocation(
                model, head_costs, mlp_costs, args.bit_options, args.target_avg_bits,
                protected=args.protected_blocks, protected_bit=args.protected_bit_width)
    elif args.allocation_unit == "linear":
        if args.allocation_solver == "dp":
            head_bits = dp_linear_allocation(
                head_costs, unit_param_counts, args.bit_options, args.target_avg_bits,
                protected=args.protected_blocks, protected_bit=args.protected_bit_width)
        else:
            head_bits = true_marginal_linear_allocation(
                head_costs, unit_param_counts, args.bit_options, args.target_avg_bits,
                protected=args.protected_blocks, protected_bit=args.protected_bit_width)
        neuron_bits = None
    elif args.allocation_mode == "true_marginal":
        head_bits, neuron_bits = true_marginal_allocation(
            model, head_costs, mlp_costs, args.bit_options, args.target_avg_bits,
            protected=args.protected_blocks)
    else:
        head_bits, neuron_bits = marginal_allocation(
            model, head_scores, mlp_scores, args.bit_options, args.target_avg_bits,
            protected=args.protected_blocks)

    group_parameter_counts = None
    pp_h, pp_n = 4*64*768, 2*768+1
    if args.allocation_unit == "block":
        group_parameter_counts = block_weight_parameter_counts(model.image_encoder)
        avg_b = weight_only_average_bits(
            head_bits, neuron_bits, group_parameter_counts
        )
        total_params = sum(
            int(row["attn_weight_params"]) + int(row["mlp_weight_params"])
            for row in group_parameter_counts.values()
        )
        weighted_bits = float(avg_b) * float(total_params)
    elif args.allocation_unit == "linear":
        weighted_bits = (head_bits.astype(np.float64) * unit_param_counts).sum()
        total_params = unit_param_counts.sum()
    else:
        weighted_bits = (head_bits.astype(np.float64)*pp_h).sum() + (neuron_bits.astype(np.float64)*pp_n).sum()
        total_params = 144*pp_h + 12*3072*pp_n
    if args.allocation_unit != "block":
        avg_b = weighted_bits / total_params
    exact_avg_error = abs(float(avg_b) - float(args.target_avg_bits))
    if args.allocation_unit == "block" and args.allocation_solver == "dp" and exact_avg_error > 1e-3:
        raise RuntimeError(
            "Exact parameter-weighted AvgW gate failed after allocation: "
            f"realized={float(avg_b):.8f}, target={float(args.target_avg_bits):.8f}"
        )
    if allocation_metadata is None and args.allocation_unit == "block":
        allocation_metadata = {
            "target_average_bits": float(args.target_avg_bits),
            "realized_average_bits": float(avg_b),
            "absolute_error": float(exact_avg_error),
            "tolerance": 1e-3,
            "group_parameter_counts": group_parameter_counts,
            "total_quantized_weight_parameters": int(total_params),
            "bias_in_weight_storage_average": False,
            "source": "cached_bitwidth_map" if args.allocation_cache else "non_dp",
        }
    eff_p = weighted_bits / 32 / 1e6
    if activation_conditioned_fisher_metadata["enabled"]:
        parameter_counts = block_weight_parameter_counts(model.image_encoder)
        exact_weight_avg_bits = weight_only_average_bits(
            head_bits, neuron_bits, parameter_counts
        )
        exact_avg_error = abs(exact_weight_avg_bits - 4.0)
        activation_conditioned_fisher_metadata["exact_avg_weight_bits_gate"] = {
            "actual": float(exact_weight_avg_bits),
            "target": 4.0,
            "absolute_error": float(exact_avg_error),
            "tolerance": 1e-3,
            "passed": bool(exact_avg_error <= 1e-3),
            "parameter_counts": parameter_counts,
        }
        activation_conditioned_fisher_metadata["method_digest"] = (
            core_qa_method_digest(
                rho=0.5,
                bit_options=args.bit_options,
                target_avg_bits=args.target_avg_bits,
                allocation_unit=args.allocation_unit,
            )
        )
        if exact_avg_error > 1e-3:
            raise RuntimeError(
                f"AC-JBL-Core exact AvgW gate failed: {exact_weight_avg_bits:.8f}"
            )
    print(f"  avg_bits={avg_b:.2f}, effective_params={eff_p:.2f}M")

    print("\n[6/7] Replace encoder ...")
    # Algorithm 1, line 11. Apply all selected bits together only after
    # probing and allocation. The prompt encoder and decoder stay FP32.
    model, bw_map = replace_encoder(
        model, head_bits, neuron_bits, args.bit_options, args.protected_blocks,
        allocation_unit=args.allocation_unit, protected_bit=args.protected_bit_width,
        fixed_activation_bit=args.fixed_activation_bit)
    if args.activation_calibration == "feature_edge_anchored":
        activation_thresholds, selected_feature_edge = run_feature_edge_oof_selection(
            model.image_encoder,
            feature_edge_cache,
            feature_edge_calibration_metadata["records"],
            device,
            expected_modules=48,
            bit_width=args.fixed_activation_bit,
            expected_domain_counts=expected_feature_edge_domain_counts,
        )
        selected_feature_edge["protocol_label"] = (
            f"feature-edge-map-conditioned-A{int(args.fixed_activation_bit)}"
        )
        selected_feature_edge["probe_consistent"] = True
        selected_feature_edge["map_conditioned"] = True
        selected_feature_edge["selection_model"] = "deployed_mixed_bit_encoder"
        selected_feature_edge["allocation_cache"] = os.path.abspath(args.allocation_cache)
        selected_feature_edge["image_only_calibration"] = (
            feature_edge_calibration_metadata
        )
        selected_feature_edge["data_budget_images"] = 32
        activation_calibration_metadata = selected_feature_edge
        if args.bias_correction in {
            "feature_edge_oof_mean",
            "feature_edge_oof_grouped_mean",
        }:
            from pilot_dual.brevitas_bias_correction import (
                run_feature_edge_bias_correction_oof,
                run_grouped_feature_edge_bias_correction_oof,
            )
            print("  Running image-only four-fold QuantLinear bias correction ...")
            bias_runner = (
                run_grouped_feature_edge_bias_correction_oof
                if args.bias_correction == "feature_edge_oof_grouped_mean"
                else run_feature_edge_bias_correction_oof
            )
            bias_correction_metadata = bias_runner(
                model.image_encoder,
                feature_edge_cache,
                feature_edge_calibration_metadata["records"],
                activation_thresholds,
                device,
                **(
                    {"deployment_alpha": args.bias_deployment_alpha}
                    if args.bias_correction == "feature_edge_oof_mean"
                    else {}
                ),
                expected_modules=48,
                expected_domain_counts=expected_feature_edge_domain_counts,
            )
            bias_correction_metadata["forward_passes"] = int(
                bias_correction_metadata["correction_estimation_forward_passes"]
                + bias_correction_metadata["candidate_scoring_forward_passes"]
            )
            if args.bias_correction == "feature_edge_oof_grouped_mean":
                selected_bias = bias_correction_metadata["selected"]
                print(
                    "  Selected grouped bias alpha=(attn="
                    f"{selected_bias['alpha_attn']:.2f}, mlp="
                    f"{selected_bias['alpha_mlp']:.2f}), Feature-Edge discrepancy="
                    f"{selected_bias['mean_feature_edge_discrepancy']:.6f}, "
                    f"proxy gate={bias_correction_metadata['proxy_gate']['passed']}"
                )
            else:
                print(
                    "  Selected bias alpha="
                    f"{bias_correction_metadata['selected']['alpha']:.2f}, "
                    "Feature-Edge discrepancy="
                    f"{bias_correction_metadata['selected']['mean_feature_edge_discrepancy']:.6f}"
                )
        del feature_edge_cache, image_only_loader
        feature_edge_cache = None
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.empty_cache()
        if args.bias_proxy_gate_only:
            proxy_output = {
                "status": "proxy_gate_only",
                "heldout_evaluation_run": False,
                "bias_correction": bias_correction_metadata,
                "activation_calibration": activation_calibration_metadata,
                "bitwidth_map": {str(index): int(bit) for index, bit in enumerate(head_bits)},
                "neuron_bitwidth_map": {
                    str(index): int(bit) for index, bit in enumerate(neuron_bits)
                },
                "target_avg_bits": float(args.target_avg_bits),
                "fixed_activation_bit": int(args.fixed_activation_bit),
                "calibration_seed": int(args.calibration_seed),
                "split_seed": int(args.split_seed),
            }
            with open(os.path.join(args.output_dir, "results.json"), "w") as handle:
                json.dump(proxy_output, handle, indent=2)
            print(f"  Proxy-only result saved to {args.output_dir}/results.json")
            return
    elif activation_thresholds is not None:
        deployment_metadata = apply_activation_thresholds(
            model, activation_thresholds, expected_modules=48
        )
        activation_calibration_metadata["deployment_applied"] = True
        activation_calibration_metadata["deployment"] = deployment_metadata
        print(
            "  Applied calibrated activation thresholds to "
            f"{deployment_metadata['applied_count']} QuantLinear modules."
        )

    if recovery_used:
        print(f"\n[7/7] QAT recovery ({args.recovery_steps} steps, v8.5 loss) ...")
        freq_weights = compute_cal_freq_weights(combined_cal)
        omega_freq = compute_omega_freq(combined_cal) if args.boundary_freq_gamma > 0 else None
        feature_teacher = sam_model_registry["vit_b"](checkpoint=args.medsam_ckpt).cpu().eval()
        for p in feature_teacher.parameters():
            p.requires_grad_(False)
        recovery_finetune(
            model, combined_cal_loader, device,
            n_steps=args.recovery_steps,
            lr=args.recovery_lr,
            feature_teacher=feature_teacher,
            feat_distill_weight=args.feat_distill_weight,
            boundary_loss_weight=args.boundary_loss_weight,
            logit_distill_weight=args.logit_distill_weight,
            freq_pred_loss_weight=args.freq_pred_loss_weight,
            freq_weights=freq_weights,
            boundary_freq_gamma=args.boundary_freq_gamma,
            contour_loss_weight=args.contour_loss_weight,
            omega_freq=omega_freq,
        )
        del feature_teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("\n[7/7] QAT recovery skipped by protocol.")

    ft_info = None
    if ft_used:
        print(f"\n[8/8] FT ({args.ft_epochs} epochs) ...")
        model, ft_info = full_finetune_fair(
            model, train_loader, per_ds_test, args.dataset_names, device,
            args.ft_epochs, args.ft_lr, args.ft_patience, args.select_best_by,
            max_ft_batches=args.max_ft_batches, max_eval_batches=args.max_eval_batches,
            eval_empty_cache=args.eval_empty_cache)
    else:
        print("\n[8/8] Full fine-tuning skipped by protocol.")

    final_all = eval_all(
        model, per_ds_test, args.dataset_names, device,
        max_batches=args.max_eval_batches, empty_cache=args.eval_empty_cache,
        evaluation_id='final')
    final = final_all["macro"]
    if activation_thresholds is not None:
        activation_calibration_metadata["post_eval_freeze_check"] = (
            verify_activation_thresholds_frozen(
                model, activation_thresholds, expected_modules=48
            )
        )

    results = {
        "commit_sha": git_state["commit_sha"],
        "archived_source_commit": git_state["archived_source_commit"],
        "git_tree_clean_at_start": git_state["tree_clean"],
        "method": (
            "Boundary-Displacement MPQ"
            if args.fisher_mode == "bl_displacement_probe"
            else "Boundary-Only MPQ"
            if args.fisher_mode == "boundary_only_probe"
            else "Global-Logit-MSE MPQ"
            if args.fisher_mode == "output_mse_probe"
            else "QErr-MPQ"
            if args.fisher_mode == "none"
            else "Existing BL-Output"
            if args.fisher_mode == "bl_output_probe"
            and args.activation_calibration == "none"
            and args.bias_correction == "none"
            else "AC-JBL-Core: Feature-Edge-conditioned BL Fisher + Marginal Allocation"
            if activation_conditioned_fisher_metadata["enabled"]
            else f"BL output-probe AvgW{args.target_avg_bits:g} + Feature-Edge + grouped OOF bias correction"
            if args.bias_correction == "feature_edge_oof_grouped_mean"
            else f"BL output-probe AvgW{args.target_avg_bits:g} + Feature-Edge + OOF bias correction"
            if args.bias_correction == "feature_edge_oof_mean"
            else f"BL output-probe AvgW{args.target_avg_bits:g} + Map-conditioned Feature-Edge"
            if args.activation_calibration == "feature_edge_anchored"
            else "BL Fisher + Marginal Allocation"
        ),
        "bit_options": args.bit_options,
        "target_avg_bits": args.target_avg_bits,
        "fixed_activation_bit": args.fixed_activation_bit,
        "activation_calibration": activation_calibration_metadata,
        "bias_correction": bias_correction_metadata,
        "activation_protocol_label": activation_calibration_metadata["protocol_label"],
        "wa_policy": "mixed-W/fixed-A" if args.fixed_activation_bit is not None else "coupled mixed-WA",
        "probe_activation_policy": args.probe_activation_policy,
        "probe_activation_bit": probe_activation_bit,
        "fisher_mode": args.fisher_mode,
        "importance_objective": (
            displacement_importance_objective(args.fisher_mode) if args.fisher_mode in displacement_modes else
            "mask_free_gt_box_prompted_boundary_weighted_output_perturbation" if args.fisher_mode == "bl_output_probe" else
            "mask_free_gt_box_prompted_local_recon_times_boundary_sensitivity" if args.fisher_mode == "bl_recon_probe" else
            "label_free_weight_quant_error" if args.fisher_mode == "none" else
            "gt_mask_segmentation_loss_probe" if args.fisher_mode == "loss_probe" else
            "gt_mask_boundary_logit_fisher" if args.fisher_mode == "bl_logit_probe" else
            "gt_mask_separable_trace_normalized_bce_boundary_dice_fisher" if args.fisher_mode == "bl_separable" else
            "gt_mask_normalized_boundary_bce_dice_fisher" if args.fisher_mode == "bl_normalized" else
            "gt_mask_weighted_dice_bce_fisher"
        ),
        "importance_uses_gt_mask": bool(
            args.fisher_mode in label_assisted_importance_modes
            or (
                args.fisher_mode in {"boundary_only_probe", "bl_displacement_probe"}
                and args.boundary_source == "gt"
            )
        ),
        "importance_uses_gt_bbox": bool(
            args.fisher_mode in label_assisted_importance_modes
            or args.fisher_mode in {"bl_output_probe", "bl_recon_probe"}
            or args.fisher_mode in displacement_modes
        ),
        "importance_uses_dice_bce_loss": bool(args.fisher_mode in {"bl", "bl_normalized", "bl_separable", "standard", "loss_probe"}),
        "activation_conditioned_fisher": activation_conditioned_fisher_metadata,
        "normalized_bl_objective": {
            "enabled": args.fisher_mode in {"bl_normalized", "bl_separable"},
            "base_bce_reduction": "per_sample_mean",
            "boundary_bce_reduction": "per_sample_weight_normalized",
            "boundary_source": args.normalized_bl_boundary_source,
            "base_weight": args.normalized_bl_base_weight,
            "boundary_weight": args.normalized_bl_boundary_weight,
            "dice_weight": args.normalized_bl_dice_weight,
        },
        "separable_fisher": separable_fisher_metadata,
        "main_table_label_free_ptq": bool(
            args.protocol == "ptq_only" and args.fisher_mode == "none"
        ),
        "main_table_mask_free_ptq": bool(
            args.protocol == "ptq_only"
            and (
                args.fisher_mode in {"bl_output_probe", "bl_recon_probe", "none", "output_mse_probe"}
                or (
                    args.fisher_mode in {"boundary_only_probe", "bl_displacement_probe"}
                    and args.boundary_source == "pseudo"
                )
            )
        ),
        "allocation_mode": args.allocation_mode,
        "allocation_unit": args.allocation_unit,
        "allocation_solver": args.allocation_solver,
        "allocation_cache": args.allocation_cache,
        "enforce_cost_monotonicity": args.enforce_cost_monotonicity,
        "block_cost_mode": block_cost_mode,
        "cost_weight_quant_granularity": args.cost_weight_quant_granularity,
        "cost_include_bias_quant_error": args.cost_include_bias_quant_error,
        "linear_unit_names": list(unit_names) if unit_names is not None else None,
        "cost_monotonicity": {
            "before": cost_monotonicity_before,
            "after": cost_monotonicity_after,
            "enforced": bool(args.enforce_cost_monotonicity),
        },
        # Algorithm 1, line 12. Preserve raw Eq. (5) and adjusted Eq. (6)
        # costs alongside the selected group map and realized bit budget.
        "cost_tables_raw": cost_table_payload_raw,
        "cost_tables_monotonic": cost_table_payload,
        "cost_tables": cost_table_payload,
        "loss_probe_batches": args.loss_probe_batches if args.fisher_mode in {"loss_probe", "bl_output_probe", "bl_recon_probe", "output_mse_probe", "boundary_only_probe", "bl_displacement_probe"} else None,
        "local_recon_batches": args.local_recon_batches if args.fisher_mode == "bl_recon_probe" else None,
        "boundary_displacement": boundary_displacement_metadata,
        "probe_integrity": probe_integrity_metadata,
        "allocation_metadata": allocation_metadata,
        "realized_avg_bits": float(avg_b),
        "group_parameter_counts": group_parameter_counts,
        "block_group_bitwidth_map": (
            {
                f"block{index:02d}": {
                    "attn": int(head_bits[index]),
                    "mlp": int(neuron_bits[index]),
                }
                for index in range(len(head_bits))
            }
            if args.allocation_unit == "block"
            else None
        ),
        "output_probe": {
            "label_free": False,
            "segmentation_mask_accessed": False,
            "gt_bbox_accessed": args.fisher_mode in {"bl_output_probe", "bl_recon_probe"},
            "prompt_source": (
                "gt_derived_bbox"
                if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"}
                else None
            ),
            "boundary_source": "fp32_pseudo_mask" if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "boundary_weight": args.output_probe_boundary_weight if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "mask_weight": args.output_probe_mask_weight if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "threshold": args.output_probe_threshold if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "reference_bit": args.output_probe_reference_bit if args.fisher_mode == "bl_recon_probe" else None,
            "aggregation": args.output_probe_aggregation if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "aggregation_groups": (
                len(args.dataset_names)
                if args.fisher_mode == "bl_output_probe"
                and args.calibration_order == "balanced"
                else 1
            ),
            "crossfit_selection": crossfit_selection_metadata,
            "trim_q": args.output_probe_trim_q if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "tail_boundary_weight": args.output_probe_tail_boundary_weight if args.fisher_mode == "bl_output_probe" else None,
            "tail_boundary_quantile": args.output_probe_tail_boundary_quantile if args.fisher_mode == "bl_output_probe" else None,
            "probe_backend": "temporary_brevitas_quantlinear" if args.fisher_mode in {"bl_output_probe", "bl_recon_probe"} else None,
            "fixed_activation_bit": args.fixed_activation_bit,
            "probe_activation_policy": args.probe_activation_policy,
            "probe_activation_bit": probe_activation_bit,
            "calibrated_activation_thresholds": activation_thresholds is not None,
        },
        "protected_blocks": args.protected_blocks,
        "protected_bit_width": args.protected_bit_width,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "train_seed": args.train_seed,
        "calibration_seed": args.calibration_seed,
        "calibration_order": args.calibration_order,
        "boundary_radius_sensitivity": args.boundary_radius_sensitivity,
        "locked_manifests": locked_manifest_metadata,
        "calibration_manifest_sha256": (
            locked_manifest_metadata["calibration_manifest_sha256"]
            if locked_manifest_metadata is not None
            else None
        ),
        "evaluation_manifest_sha256": (
            locked_manifest_metadata["evaluation_manifest_sha256"]
            if locked_manifest_metadata is not None
            else None
        ),
        "calibration_domain_counts": (
            locked_manifest_metadata["calibration_domain_counts"]
            if locked_manifest_metadata is not None
            else None
        ),
        "observer_calibration_prefix_policy": (
            "domain_round_robin" if args.calibration_order == "balanced" else "dataset_concat"
        ),
        "split_fingerprint": split_fingerprint(
            args.data_roots, args.dataset_names, args.cal_sizes, args.split_seed,
            calibration_seed=args.calibration_seed),
        "deterministic": {
            "torch_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "torch_cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "train_loader_generator_seed": args.train_seed + 100003,
        },
        "avg_bits": float(avg_b),
        "effective_params_M": float(eff_p),
        "compression_x": float(32.0 / avg_b) if avg_b else None,
        "revision_alignment": {
            "eq5_boundary_leverage_fisher": args.fisher_mode in {"bl_logit_probe", "bl_output_probe"},
            "dice_bce_decoupled_for_main_path": args.fisher_mode == "bl_output_probe",
            "label_free_boundary_leverage": False,
            "mask_free_gt_box_prompted_boundary_leverage": (
                args.fisher_mode == "bl_output_probe"
            ),
            "historical_weighted_loss_bl": args.fisher_mode == "bl",
            "eq7_constrained_allocation": args.allocation_unit in {"block", "linear"} and args.allocation_solver == "dp",
            "actual_quant_granularity_matched": args.allocation_unit in {"block", "linear"},
        },
        "cal_sizes": args.cal_sizes,
        "pi_r": pi_r.tolist(),
        "recovery_steps": args.recovery_steps,
        "recovery_lr": args.recovery_lr,
        "ft_epochs": args.ft_epochs,
        "ft_lr": args.ft_lr,
        "ft_patience": args.ft_patience,
        "select_best_by": args.select_best_by,
        "debug_limits": {
            "max_ft_batches": args.max_ft_batches,
            "max_eval_batches": args.max_eval_batches,
        },
        "runtime_options": {
            "baseline_cache": args.baseline_cache,
            "skip_baseline_eval": args.skip_baseline_eval,
            "eval_empty_cache": args.eval_empty_cache,
        },
        "ft_selection": ft_info,
        "boundary_freq_gamma": args.boundary_freq_gamma,
        "contour_loss_weight": args.contour_loss_weight,
        "batch_sizes": {
            "cal": args.cal_bs,
            "recovery": args.recovery_bs,
            "full_finetune": args.ft_bs,
            "eval": args.eval_bs,
        },
        "baseline": baseline,
        "baseline_per_dataset": baseline_all["per_dataset"],
        "baseline_per_case": baseline_all.get("per_case"),
        "final": final,
        "final_per_dataset": final_all["per_dataset"],
        "final_per_case": final_all["per_case"],
        "final_evaluation_runtime": final_all.get("evaluation_runtime"),
        "evaluation_manifests": final_all.get("evaluation_manifests"),
        "bitwidth_map": bw_map,
    }
    if (
        args.activation_calibration == "feature_edge_anchored"
        and get_evaluation_runtime()["scope"] == "heldout_20pct"
    ):
        w3a3_trial = int(args.fixed_activation_bit) == 3
        registered_polyp_trial = args.dataset_names == [
            "Kvasir", "ColonDB", "ClinicDB"
        ]
        allocation_reference_trial = w3a3_trial or not registered_polyp_trial
        grouped_bias_trial = args.bias_correction == "feature_edge_oof_grouped_mean"
        reference = (
            {
                "method": (
                    f"Raw BL output-probe AvgW{args.target_avg_bits:g}/"
                    f"A{int(args.fixed_activation_bit)}"
                ),
                "mean_dice": float(cached_result["final"]["mean_dice"]),
                "mean_boundary_f1": float(
                    cached_result["final"]["mean_boundary_f1"]
                ),
                "mean_hd95": float(cached_result["final"]["mean_hd95"]),
            }
            if allocation_reference_trial
            else
            {
                "method": "AvgW4 Feature-Edge + global OOF bias alpha=0.5",
                "mean_dice": 0.898983507729937,
                "mean_boundary_f1": 0.423761936933061,
                "mean_hd95": 26.88174457235627,
            }
            if grouped_bias_trial
            else {
                "method": "BL output-probe AvgW4 + frozen W8-selected Feature-Edge",
                "mean_dice": 0.892788,
                "mean_boundary_f1": 0.396887,
                "mean_hd95": 28.6467,
            }
        )
        deltas = {
            "dice": float(final["mean_dice"]) - reference["mean_dice"],
            "boundary_f1": (
                float(final["mean_boundary_f1"]) - reference["mean_boundary_f1"]
            ),
            "hd95": float(final["mean_hd95"]) - reference["mean_hd95"],
        }
        dice_delta_minimum = (
            0.002 if grouped_bias_trial and not allocation_reference_trial else 0.003
        )
        gate = {
            "dice_delta_minimum": dice_delta_minimum,
            "boundary_f1_delta_minimum": 0.0,
            "hd95_delta_maximum": 0.0,
            "dice_pass": deltas["dice"] >= dice_delta_minimum,
            "boundary_f1_pass": deltas["boundary_f1"] >= 0.0,
            "hd95_pass": deltas["hd95"] <= 0.0,
        }
        gate["passed"] = all(
            gate[key] for key in ("dice_pass", "boundary_f1_pass", "hd95_pass")
        )
        results["preregistered_acceptance"] = {
            "reference": reference,
            "deltas": deltas,
            "gate": gate,
            "decision": (
                "advance_low_bit_or_external_dataset_to_next_stage"
                if gate["passed"] and allocation_reference_trial
                else "stop_low_bit_or_external_dataset_feature_edge_bias"
                if allocation_reference_trial
                else
                "grouped_bias_correction_passed"
                if gate["passed"] and grouped_bias_trial
                else "freeze_global_bias_alpha_0.5"
                if grouped_bias_trial
                else
                "feature_edge_bias_correction_passed"
                if gate["passed"] and args.bias_correction == "feature_edge_oof_mean"
                else "stop_feature_edge_bias_correction"
                if args.bias_correction == "feature_edge_oof_mean"
                else "map_conditioned_feature_edge_passed"
                if gate["passed"]
                else "stop_map_conditioned_feature_edge"
            ),
        }
    elif args.activation_calibration == "feature_edge_anchored":
        results["preregistered_acceptance"] = {
            "decision": "full_noncalibration_confirmation_only",
            "heldout_selection_gate_applied": False,
            "uses_full_evaluation_for_model_selection": False,
        }
    if args.activation_calibration == "feature_edge_frozen":
        raw_ahc_diagnostic = {
            "reference": {
                "mean_dice": 0.902368,
                "mean_boundary_f1": 0.430192,
                "mean_hd95": 22.8161,
            },
            "dice_delta": float(final["mean_dice"]) - 0.902368,
            "boundary_f1_delta": float(final["mean_boundary_f1"]) - 0.430192,
            "hd95_delta": float(final["mean_hd95"]) - 22.8161,
        }
        if activation_conditioned_fisher_metadata["enabled"]:
            same_threshold_gate = {
                "dice_delta": float(final["mean_dice"]) - float(baseline["mean_dice"]),
                "boundary_f1_delta": float(final["mean_boundary_f1"]) - float(baseline["mean_boundary_f1"]),
                "hd95_delta": float(final["mean_hd95"]) - float(baseline["mean_hd95"]),
            }
            same_threshold_gate.update({
                "dice_pass": same_threshold_gate["dice_delta"] >= 0.003,
                "boundary_f1_pass": same_threshold_gate["boundary_f1_delta"] >= 0.0,
                "hd95_pass": same_threshold_gate["hd95_delta"] <= 1.0,
            })
            same_threshold_gate["passed"] = all(
                same_threshold_gate[key]
                for key in ("dice_pass", "boundary_f1_pass", "hd95_pass")
            )
            historical_core_reference = {
                "mean_dice": 0.863726,
                "mean_boundary_f1": 0.307534,
                "mean_hd95": 34.7040,
            }
            historical_core_gate = {
                "dice_pass": float(final["mean_dice"]) >= historical_core_reference["mean_dice"],
                "boundary_f1_pass": float(final["mean_boundary_f1"]) >= historical_core_reference["mean_boundary_f1"],
                "hd95_pass": float(final["mean_hd95"]) <= historical_core_reference["mean_hd95"] + 1.0,
            }
            historical_core_gate["passed"] = all(historical_core_gate.values())
            ac_jbl_core_gate = {
                "same_threshold_uniform_w4": same_threshold_gate,
                "historical_backend_matched_core": {
                    "reference": historical_core_reference,
                    **historical_core_gate,
                },
            }
            ac_jbl_core_gate["passed"] = (
                same_threshold_gate["passed"] and historical_core_gate["passed"]
            )
            results["preregistered_acceptance"] = {
                "ac_jbl_core_gate": ac_jbl_core_gate,
                "raw_ahc_diagnostic": raw_ahc_diagnostic,
                "decision": (
                    "ac_jbl_core_seed43_passed"
                    if ac_jbl_core_gate["passed"]
                    else "ac_jbl_core_seed43_failed_no_extra_seed_or_residual"
                ),
            }
        else:
            final_gate = {
                "dice_threshold": 0.902368,
                "boundary_f1_threshold": 0.430192,
                "hd95_threshold": 23.8161,
                "dice_pass": float(final["mean_dice"]) > 0.902368,
                "boundary_f1_pass": float(final["mean_boundary_f1"]) >= 0.430192,
                "hd95_pass": float(final["mean_hd95"]) <= 23.8161,
            }
            final_gate["passed"] = all(
                final_gate[key]
                for key in ("dice_pass", "boundary_f1_pass", "hd95_pass")
            )
            results["preregistered_acceptance"] = {
                "frozen_avgw4_gate": final_gate,
                "raw_ahc_diagnostic": raw_ahc_diagnostic,
                "decision": (
                    "frozen_avgw4_gate_passed"
                    if final_gate["passed"]
                    else "frozen_avgw4_gate_failed"
                ),
            }
    results.update(protocol_result_fields(args, recovery_used, ft_used))
    results["formal_ptq_validation"] = formal_ptq_validation
    uniform_w4_control = False
    if cached_result is not None:
        try:
            from pilot_dual.build_uniform_w4_allocation_cache import (
                apply_uniform_w4_result_metadata,
                is_uniform_w4_control,
            )
        except Exception:
            from build_uniform_w4_allocation_cache import (
                apply_uniform_w4_result_metadata,
                is_uniform_w4_control,
            )
        uniform_w4_control = is_uniform_w4_control(cached_result)
        if uniform_w4_control:
            apply_uniform_w4_result_metadata(results, cached_result)
    try:
        try:
            from pilot_dual.baseline_metadata import get_baseline_result_metadata
        except Exception:
            from baseline_metadata import get_baseline_result_metadata
        method_key = "uniform_ptq" if uniform_w4_control else "ours_bl_fisher"
        adapter_label = "uniform-control" if uniform_w4_control else "ours"
        source_metadata = get_baseline_result_metadata(
            method_key,
            official_or_adapted=adapter_label,
            shared_medsam_ft_used=ft_used,
            result_label=adapted_result_label(adapter_label, ft_used),
        )
        _merge_source_metadata_preserving_run_commit(results, source_metadata)
    except Exception as exc:
        results["baseline_metadata_error"] = str(exc)

    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"  Dice: {final['mean_dice']:.4f} vs 0.9550 -> {'OK' if final['mean_dice']>=0.9550 else 'FAIL'}")
    print(f"  BF1:  {final['mean_boundary_f1']:.4f} vs 0.6462 -> {'OK' if final['mean_boundary_f1']>=0.6462 else 'FAIL'}")
    print(f"  HD95: {final['mean_hd95']:.1f} vs 5.12 -> {'OK' if final['mean_hd95']<=5.12 else 'FAIL'}")
    print(f"  Params: {eff_p:.2f}M vs 12.1M -> {'OK' if eff_p<=12.1 else 'FAIL'}")


if __name__ == "__main__":
    main()
