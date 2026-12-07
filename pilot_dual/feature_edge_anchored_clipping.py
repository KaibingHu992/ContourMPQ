"""Image-only Feature-Edge Anchored Clipping for native Brevitas A4."""

import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from pilot_dual.brevitas_activation_calibration import (
    apply_activation_thresholds,
    encoder_linear_modules,
    quantlinear_weight_digest,
    snapshot_activation_thresholds,
    verify_activation_thresholds_frozen,
)


DEFAULT_RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_HISTOGRAM_BINS = 512
DEFAULT_LOG2_MIN = -20.0
DEFAULT_LOG2_MAX = 8.0


def histogram_bin_centers(
    bins=DEFAULT_HISTOGRAM_BINS,
    log2_min=DEFAULT_LOG2_MIN,
    log2_max=DEFAULT_LOG2_MAX,
):
    if int(bins) <= 1:
        raise ValueError("Histogram bins must be greater than one")
    if not float(log2_min) < float(log2_max):
        raise ValueError("Histogram log2 bounds must be increasing")
    edges = np.linspace(float(log2_min), float(log2_max), int(bins) + 1)
    return np.exp2((edges[:-1] + edges[1:]) * 0.5)


def signed_log_histogram(
    tensor,
    bins=DEFAULT_HISTOGRAM_BINS,
    log2_min=DEFAULT_LOG2_MIN,
    log2_max=DEFAULT_LOG2_MAX,
):
    """Return fixed-grid positive and negative magnitude histograms."""
    values = tensor.detach().rename(None).float().reshape(-1)
    if values.numel() == 0:
        raise ValueError("Cannot histogram an empty activation tensor")

    def one_side(magnitudes):
        magnitudes = magnitudes[magnitudes > 0]
        if magnitudes.numel() == 0:
            return np.zeros(int(bins), dtype=np.int64)
        logs = magnitudes.log2().clamp(float(log2_min), float(log2_max))
        width = (float(log2_max) - float(log2_min)) / int(bins)
        indices = torch.floor((logs - float(log2_min)) / width).long()
        indices.clamp_(0, int(bins) - 1)
        return torch.bincount(indices, minlength=int(bins)).cpu().numpy().astype(
            np.int64, copy=False
        )

    return {
        "positive": one_side(values[values > 0]),
        "negative": one_side(-values[values < 0]),
        "zero_count": int((values == 0).sum().item()),
        "value_count": int(values.numel()),
        "absolute_max": float(values.abs().max().item()),
    }


def _brevitas_signed_reconstruction(centers, threshold, negative, bit_width=4):
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("Activation threshold must be finite and positive")
    bit_width = int(bit_width)
    if bit_width < 2:
        raise ValueError("Signed activation bit width must be at least two")
    step_denominator = 2 ** (bit_width - 1)
    qmin = -step_denominator
    qmax = step_denominator - 1
    step = threshold / float(step_denominator)
    signed = -centers if negative else centers
    quantized = np.rint(signed / step)
    quantized = np.clip(quantized, float(qmin), float(qmax)) * step
    return signed, quantized


def histogram_quantization_error(
    positive_counts,
    negative_counts,
    centers,
    threshold,
    bit_width=4,
):
    """Compute Brevitas signed clipping and rounding MSE from a histogram."""
    positive_counts = np.asarray(positive_counts, dtype=np.float64)
    negative_counts = np.asarray(negative_counts, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if positive_counts.shape != centers.shape or negative_counts.shape != centers.shape:
        raise ValueError("Histogram counts and centers must have identical shapes")
    total_count = float(positive_counts.sum() + negative_counts.sum())
    if total_count <= 0.0:
        raise ValueError("Histogram has no non-zero activation values")

    bit_width = int(bit_width)
    if bit_width < 2:
        raise ValueError("Signed activation bit width must be at least two")
    step_denominator = 2 ** (bit_width - 1)
    qmax = step_denominator - 1
    pos_values, pos_quantized = _brevitas_signed_reconstruction(
        centers, threshold, negative=False, bit_width=bit_width
    )
    neg_values, neg_quantized = _brevitas_signed_reconstruction(
        centers, threshold, negative=True, bit_width=bit_width
    )
    pos_error = (pos_values - pos_quantized) ** 2
    neg_error = (neg_values - neg_quantized) ** 2
    step = float(threshold) / float(step_denominator)
    pos_clipped = centers > float(qmax) * step
    neg_clipped = centers > float(step_denominator) * step

    clipped_count = float(
        positive_counts[pos_clipped].sum() + negative_counts[neg_clipped].sum()
    )
    clipping_sse = float(
        (positive_counts[pos_clipped] * pos_error[pos_clipped]).sum()
        + (negative_counts[neg_clipped] * neg_error[neg_clipped]).sum()
    )
    rounding_sse = float(
        (positive_counts[~pos_clipped] * pos_error[~pos_clipped]).sum()
        + (negative_counts[~neg_clipped] * neg_error[~neg_clipped]).sum()
    )
    return {
        "mse": (clipping_sse + rounding_sse) / total_count,
        "clipping_mse": clipping_sse / total_count,
        "rounding_mse": rounding_sse / total_count,
        "clipped_count": int(clipped_count),
        "clipping_ratio": clipped_count / total_count,
        "nonzero_count": int(total_count),
    }


def omse_threshold_from_histogram(
    positive_counts,
    negative_counts,
    centers,
    candidate_thresholds=None,
    anchor=1.0,
    bit_width=4,
):
    """Find the finite-grid signed threshold minimizing clipping plus rounding MSE."""
    centers = np.asarray(centers, dtype=np.float64)
    if candidate_thresholds is None:
        candidate_thresholds = np.unique(
            np.concatenate([centers, np.asarray([float(anchor)], dtype=np.float64)])
        )
    candidates = np.asarray(candidate_thresholds, dtype=np.float64)
    if candidates.ndim != 1 or candidates.size == 0:
        raise ValueError("OMSE candidate thresholds must be a non-empty vector")
    if np.any(~np.isfinite(candidates)) or np.any(candidates <= 0.0):
        raise ValueError("OMSE candidate thresholds must be finite and positive")

    rows = []
    for threshold in candidates:
        row = histogram_quantization_error(
            positive_counts,
            negative_counts,
            centers,
            float(threshold),
            bit_width=bit_width,
        )
        row["threshold"] = float(threshold)
        rows.append(row)
    selected = min(
        rows,
        key=lambda row: (
            float(row["mse"]),
            abs(math.log(float(row["threshold"]) / float(anchor))),
            float(row["threshold"]),
        ),
    )
    return dict(selected)


def anchored_thresholds(omse_thresholds, rho, anchor=1.0):
    rho = float(rho)
    anchor = float(anchor)
    if rho < 0.0 or rho > 1.0:
        raise ValueError("rho must be in [0, 1]")
    if not math.isfinite(anchor) or anchor <= 0.0:
        raise ValueError("anchor must be finite and positive")
    if rho == 0.0:
        return {name: anchor for name in omse_thresholds}
    thresholds = {}
    for name, threshold in omse_thresholds.items():
        threshold = float(threshold)
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError(f"Invalid OMSE threshold for {name}: {threshold}")
        thresholds[name] = float(
            math.exp((1.0 - rho) * math.log(anchor) + rho * math.log(threshold))
        )
    return thresholds


def feature_edge_weights(reference, edge_weight=4.0, epsilon=1e-12):
    """Construct 1 + lambda * normalized FP32 feature-gradient magnitude."""
    if reference.ndim != 4:
        raise ValueError("Encoder features must have shape [B, C, H, W]")
    reference = reference.float()
    dx = F.pad(reference[:, :, :, 1:] - reference[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(reference[:, :, 1:, :] - reference[:, :, :-1, :], (0, 0, 0, 1))
    magnitude = (dx.square().mean(dim=1) + dy.square().mean(dim=1)).sqrt()
    maximum = magnitude.flatten(1).amax(dim=1).view(-1, 1, 1)
    normalized = torch.where(
        maximum > float(epsilon), magnitude / maximum.clamp_min(float(epsilon)),
        torch.zeros_like(magnitude),
    )
    return 1.0 + float(edge_weight) * normalized


def feature_edge_discrepancy(quantized, reference, weights, epsilon=1e-12):
    if quantized.shape != reference.shape:
        raise ValueError("Quantized and reference features must have identical shapes")
    if weights.shape != (reference.shape[0], reference.shape[2], reference.shape[3]):
        raise ValueError("Feature-edge weights must have shape [B, H, W]")
    per_pixel = (quantized.float() - reference.float()).square().sum(dim=1)
    numerator = (per_pixel * weights.float()).flatten(1).sum(dim=1)
    denominator = weights.float().flatten(1).sum(dim=1).clamp_min(float(epsilon))
    return (numerator / denominator).mean()


def make_oof_folds(records, num_folds=4):
    if int(num_folds) <= 1:
        raise ValueError("OOF selection requires at least two folds")
    folds = [[] for _ in range(int(num_folds))]
    for index, _record in enumerate(records):
        folds[index % int(num_folds)].append(index)
    if any(not fold for fold in folds):
        raise ValueError("Every OOF fold must contain at least one sample")
    all_indices = [index for fold in folds for index in fold]
    if sorted(all_indices) != list(range(len(records))):
        raise RuntimeError("Each calibration sample must appear in exactly one OOF fold")
    sizes = [len(fold) for fold in folds]
    if max(sizes) - min(sizes) > 1:
        raise RuntimeError("OOF fold sizes are imbalanced")
    return folds


@torch.inference_mode()
def collect_feature_edge_cache(
    encoder,
    loader,
    device,
    max_samples=32,
    expected_modules=48,
    bins=DEFAULT_HISTOGRAM_BINS,
    log2_min=DEFAULT_LOG2_MIN,
    log2_max=DEFAULT_LOG2_MAX,
    edge_weight=4.0,
):
    """Cache images, FP32 features, edge weights, and per-image layer histograms."""
    modules = encoder_linear_modules(encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} encoder Linear modules, found {len(modules)}"
        )
    observations = {name: [] for name in modules}
    current = {}
    handles = []

    def make_hook(name):
        def hook(_module, inputs):
            if name in current:
                raise RuntimeError(f"Activation hook fired more than once for {name}")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise ValueError(f"Missing tensor input for activation module {name}")
            current[name] = signed_log_histogram(
                inputs[0], bins=bins, log2_min=log2_min, log2_max=log2_max
            )
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    images = []
    references = []
    edge_weights = []
    case_ids = []
    source_indices = []
    started = time.perf_counter()
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    encoder.eval()
    try:
        loader_iterator = iter(loader)
        for _ in range(int(max_samples)):
            try:
                batch = next(loader_iterator)
            except StopIteration:
                break
            if set(batch) != {"image", "case_id", "source_index"}:
                raise RuntimeError(f"Unexpected image-only batch fields: {sorted(batch)}")
            batch_size = int(batch["image"].shape[0])
            if batch_size != 1:
                raise ValueError(
                    "Feature-Edge calibration requires image batch size exactly one"
                )
            if len(batch["case_id"]) != 1 or int(batch["source_index"].numel()) != 1:
                raise ValueError("Feature-Edge case identity fields must contain one item")
            current.clear()
            image = batch["image"].to(device, non_blocking=True)
            reference = encoder(image)
            if set(current) != set(modules):
                missing = sorted(set(modules) - set(current))
                raise RuntimeError(f"Activation hooks did not fire exactly once: {missing[:5]}")
            for name in modules:
                observations[name].append(current[name])
            weights = feature_edge_weights(reference, edge_weight=edge_weight)
            images.append(image.detach().cpu().float())
            references.append(reference.detach().cpu().float())
            edge_weights.append(weights.detach().cpu().float())
            case_ids.append(str(batch["case_id"][0]))
            source_indices.append(int(batch["source_index"].reshape(-1)[0].item()))
            del image, reference, weights
    finally:
        for handle in handles:
            handle.remove()

    if len(images) != int(max_samples):
        raise ValueError(
            f"Expected exactly {max_samples} image-only calibration samples, got {len(images)}"
        )
    stacked = {}
    for name, rows in observations.items():
        if len(rows) != len(images):
            raise RuntimeError(f"Incomplete activation histograms for {name}")
        stacked[name] = {
            "positive": np.stack([row["positive"] for row in rows], axis=0),
            "negative": np.stack([row["negative"] for row in rows], axis=0),
            "zero_count": np.asarray([row["zero_count"] for row in rows], dtype=np.int64),
            "value_count": np.asarray([row["value_count"] for row in rows], dtype=np.int64),
            "absolute_max": np.asarray([row["absolute_max"] for row in rows], dtype=np.float64),
        }
    tensor_cache_bytes = int(sum(
        tensor.numel() * tensor.element_size()
        for group in (images, references, edge_weights)
        for tensor in group
    ))
    histogram_cache_bytes = int(sum(
        array.nbytes
        for module_histograms in stacked.values()
        for array in module_histograms.values()
    ))
    elapsed = time.perf_counter() - started
    peak_memory = None
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        peak_memory = int(torch.cuda.max_memory_allocated(device))
    return {
        "images": images,
        "references": references,
        "edge_weights": edge_weights,
        "case_ids": case_ids,
        "source_indices": source_indices,
        "histograms": stacked,
        "histogram_centers": histogram_bin_centers(bins, log2_min, log2_max),
        "metadata": {
            "fp32_forward_passes": len(images),
            "samples": len(images),
            "module_count": len(modules),
            "histogram_bins": int(bins),
            "histogram_log2_min": float(log2_min),
            "histogram_log2_max": float(log2_max),
            "edge_weight": float(edge_weight),
            "batch_fields_accessed": ["image", "case_id", "source_index"],
            "gt_mask_accessed": False,
            "bbox_accessed": False,
            "backward_passes": 0,
            "tensor_cache_bytes": tensor_cache_bytes,
            "histogram_cache_bytes": histogram_cache_bytes,
            "total_cache_bytes": tensor_cache_bytes + histogram_cache_bytes,
            "peak_gpu_memory_bytes": peak_memory,
            "elapsed_seconds": float(elapsed),
        },
    }


def estimate_omse_thresholds(cache, sample_indices, bit_width=4):
    indices = np.asarray(list(sample_indices), dtype=np.int64)
    if indices.size == 0:
        raise ValueError("OMSE estimation requires at least one sample")
    centers = cache["histogram_centers"]
    thresholds = {}
    diagnostics = {}
    for name, histograms in cache["histograms"].items():
        positive = histograms["positive"][indices].sum(axis=0)
        negative = histograms["negative"][indices].sum(axis=0)
        selected = omse_threshold_from_histogram(
            positive, negative, centers, bit_width=bit_width
        )
        thresholds[name] = float(selected["threshold"])
        diagnostics[name] = selected
    return thresholds, diagnostics


def feature_edge_method_digest(rho=0.5, anchor=1.0, bit_width=4):
    """Hash the frozen method hyperparameters, not data-dependent thresholds."""
    bit_width = int(bit_width)
    payload = {
        "method": "feature_edge_anchored_clipping_fixed_rho",
        "rho": float(rho),
        "anchor": float(anchor),
        "histogram_bins": DEFAULT_HISTOGRAM_BINS,
        "histogram_log2_min": DEFAULT_LOG2_MIN,
        "histogram_log2_max": DEFAULT_LOG2_MAX,
    }
    if bit_width == 4:
        payload.update({"a4_levels": [-8, 7], "a4_step_denominator": 8})
    else:
        payload.update({
            "activation_bit_width": bit_width,
            "signed_levels": [-(2 ** (bit_width - 1)), 2 ** (bit_width - 1) - 1],
            "step_denominator": 2 ** (bit_width - 1),
        })
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def feature_edge_calibration_manifest_digest(records):
    canonical = []
    seen = set()
    for record in records:
        case_id = str(record.get("case_id", ""))
        if "/" not in case_id:
            raise ValueError("Feature-Edge records require canonical domain/case IDs")
        source_index = int(record["source_index"])
        identity = (case_id, source_index)
        if identity in seen:
            raise ValueError(f"Duplicate Feature-Edge calibration identity: {identity}")
        seen.add(identity)
        canonical.append(
            {
                "case_id": case_id,
                "source_index": source_index,
                "domain_index": int(record["domain_index"]),
            }
        )
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def refit_feature_edge_thresholds(
    encoder,
    cache,
    records,
    rho=0.5,
    expected_modules=48,
    manifest_digest=None,
):
    """Refit thresholds on a new 32-image manifest with the preregistered rho."""
    rho = float(rho)
    if rho != 0.5:
        raise ValueError("The frozen Feature-Edge continuation requires rho=0.5")
    if len(records) != len(cache["images"]) or len(records) != 32:
        raise ValueError("Fixed-rho Feature-Edge refit requires exactly 32 aligned samples")
    domain_counts = [
        sum(int(record["domain_index"]) == domain for record in records)
        for domain in range(3)
    ]
    if domain_counts != [11, 11, 10]:
        raise ValueError("Fixed-rho Feature-Edge domain counts must be 11/11/10")
    if not isinstance(manifest_digest, str) or not manifest_digest:
        raise ValueError("Fixed-rho Feature-Edge requires a calibration manifest digest")
    computed_manifest_digest = feature_edge_calibration_manifest_digest(records)
    if manifest_digest != computed_manifest_digest:
        raise ValueError("Feature-Edge calibration manifest digest mismatch")
    expected_case_ids = [str(record["case_id"]) for record in records]
    expected_source_indices = [int(record["source_index"]) for record in records]
    if list(cache.get("case_ids", [])) != expected_case_ids:
        raise ValueError("Feature-Edge cache case IDs do not match the manifest order")
    if list(cache.get("source_indices", [])) != expected_source_indices:
        raise ValueError("Feature-Edge cache source indices do not match the manifest order")

    anchor_thresholds = snapshot_activation_thresholds(
        encoder, expected_modules=expected_modules
    )
    non_anchor = {
        name: value
        for name, value in anchor_thresholds.items()
        if abs(float(value) - 1.0) > 1e-6
    }
    if non_anchor:
        raise RuntimeError(
            "Fixed-rho Feature-Edge requires the exact threshold 1.0 anchor: "
            f"{list(non_anchor.items())[:5]}"
        )

    weight_digest_before = quantlinear_weight_digest(encoder)
    full_indices = list(range(32))
    omse_thresholds, omse_diagnostics = estimate_omse_thresholds(
        cache, full_indices
    )
    selected_thresholds = anchored_thresholds(
        omse_thresholds, rho=rho, anchor=1.0
    )
    deployment = apply_activation_thresholds(
        encoder, selected_thresholds, expected_modules=expected_modules
    )
    verification = verify_activation_thresholds_frozen(
        encoder, selected_thresholds, expected_modules=expected_modules
    )
    weight_digest_after = quantlinear_weight_digest(encoder)
    if weight_digest_after != weight_digest_before:
        raise RuntimeError("QuantLinear weights changed during fixed-rho refit")

    threshold_values = np.asarray(
        list(selected_thresholds.values()), dtype=np.float64
    )
    diagnostics = {}
    for name, histograms in cache["histograms"].items():
        deployed = histogram_quantization_error(
            histograms["positive"].sum(axis=0),
            histograms["negative"].sum(axis=0),
            cache["histogram_centers"],
            selected_thresholds[name],
        )
        omse = omse_diagnostics[name]
        diagnostics[name] = {
            "omse_threshold": float(omse_thresholds[name]),
            "omse_mse": float(omse["mse"]),
            "omse_clipping_mse": float(omse["clipping_mse"]),
            "omse_rounding_mse": float(omse["rounding_mse"]),
            "selected_threshold": float(selected_thresholds[name]),
            "deployed_mse": float(deployed["mse"]),
            "deployed_clipping_mse": float(deployed["clipping_mse"]),
            "deployed_rounding_mse": float(deployed["rounding_mse"]),
            "deployed_clipping_ratio": float(deployed["clipping_ratio"]),
        }

    return selected_thresholds, {
        "method": "feature_edge_anchored_clipping_fixed_rho",
        "protocol_label": "feature-edge-fixed-rho-refit-A4",
        "rho": rho,
        "rho_frozen": True,
        "selected_rho_source": "runtime-frozen W8A4 seed43 preregistration",
        "method_digest": feature_edge_method_digest(rho=rho, anchor=1.0),
        "calibration_manifest_digest": manifest_digest,
        "label_free": True,
        "gt_mask_accessed": False,
        "bbox_accessed": False,
        "uses_prompt_encoder": False,
        "uses_mask_decoder": False,
        "uses_heldout_data_for_selection": False,
        "samples": 32,
        "domain_counts": domain_counts,
        "fp32_forward_passes": int(cache["metadata"]["fp32_forward_passes"]),
        "quantized_candidate_forward_passes": 0,
        "backward_passes": 0,
        "full_data_omse_thresholds": omse_thresholds,
        "selected_thresholds": selected_thresholds,
        "threshold_diagnostics": diagnostics,
        "threshold_summary": {
            "count": int(threshold_values.size),
            "min": float(threshold_values.min()),
            "median": float(np.median(threshold_values)),
            "mean": float(threshold_values.mean()),
            "max": float(threshold_values.max()),
            "non_default_count": int(
                np.sum(np.abs(threshold_values - 1.0) > 1e-6)
            ),
        },
        "deployment_applied": True,
        "deployment": deployment,
        "scale_verification": verification,
        "weight_sha256_before": weight_digest_before,
        "weight_sha256_after": weight_digest_after,
        "weight_unchanged": True,
        "cache": cache["metadata"],
    }


@torch.inference_mode()
def score_feature_edge_candidate(encoder, cache, sample_indices, device):
    scores = []
    for index in sample_indices:
        quantized = encoder(cache["images"][index].to(device=device, dtype=torch.float32))
        score = feature_edge_discrepancy(
            quantized,
            cache["references"][index].to(device=device, dtype=torch.float32),
            cache["edge_weights"][index].to(device=device, dtype=torch.float32),
        )
        scores.append(float(score.item()))
        del quantized, score
    if not scores:
        raise ValueError("Feature-edge scoring requires at least one sample")
    return float(np.mean(scores)), scores


def choose_rho(rows):
    if not rows:
        raise ValueError("No rho candidates were evaluated")
    return min(
        rows,
        key=lambda row: (
            float(row["mean_feature_edge_discrepancy"]),
            abs(float(row["rho"])),
            float(row["rho"]),
        ),
    )


def run_feature_edge_oof_selection(
    encoder,
    cache,
    records,
    device,
    rhos=DEFAULT_RHOS,
    expected_modules=48,
    bit_width=4,
    expected_domain_counts=(11, 11, 10),
):
    """Select one global rho by four-fold OOF scoring and apply full-data thresholds."""
    rhos = tuple(float(rho) for rho in rhos)
    if rhos != DEFAULT_RHOS:
        raise ValueError(f"This preregistered pilot requires rhos={DEFAULT_RHOS}")
    if len(records) != len(cache["images"]):
        raise ValueError("Calibration records and cached samples must align")
    if len(records) != 32:
        raise ValueError("The preregistered Feature-Edge selection requires 32 samples")
    expected_domain_counts = [int(value) for value in expected_domain_counts]
    domain_counts = [
        sum(int(record["domain_index"]) == domain for record in records)
        for domain in range(len(expected_domain_counts))
    ]
    if domain_counts != expected_domain_counts:
        raise ValueError(
            "Feature-Edge domain counts do not match the registered balanced prefix: "
            f"{domain_counts} != {expected_domain_counts}"
        )
    folds = make_oof_folds(records, num_folds=4)
    if [len(fold) for fold in folds] != [8, 8, 8, 8]:
        raise RuntimeError("Feature-Edge requires four exact eight-image selection folds")
    all_indices = set(range(len(records)))
    anchor_thresholds = snapshot_activation_thresholds(
        encoder, expected_modules=expected_modules
    )
    non_anchor = {
        name: value for name, value in anchor_thresholds.items()
        if abs(float(value) - 1.0) > 1e-6
    }
    if non_anchor:
        raise RuntimeError(
            f"Feature-Edge requires the exact default threshold 1.0 anchor: {list(non_anchor.items())[:5]}"
        )
    weight_digest_before = quantlinear_weight_digest(encoder)
    candidate_scores = {rho: [] for rho in rhos}
    per_fold = []
    quantized_forward_passes = 0
    started = time.perf_counter()
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for fold_index, validation_indices in enumerate(folds):
        validation_set = set(validation_indices)
        training_indices = sorted(all_indices - validation_set)
        if validation_set.intersection(training_indices):
            raise RuntimeError("OOF statistics and selection folds overlap")
        omse_thresholds, _ = estimate_omse_thresholds(
            cache, training_indices, bit_width=bit_width
        )
        fold_rows = []
        for rho in rhos:
            thresholds = anchored_thresholds(omse_thresholds, rho, anchor=1.0)
            apply_activation_thresholds(
                encoder, thresholds, expected_modules=expected_modules
            )
            verify_activation_thresholds_frozen(
                encoder, thresholds, expected_modules=expected_modules
            )
            score, per_image = score_feature_edge_candidate(
                encoder, cache, validation_indices, device
            )
            quantized_forward_passes += len(validation_indices)
            candidate_scores[rho].append(score)
            fold_rows.append({
                "rho": float(rho),
                "feature_edge_discrepancy": float(score),
                "per_image_discrepancy": per_image,
            })
        per_fold.append({
            "fold": int(fold_index),
            "statistics_indices": training_indices,
            "selection_indices": list(validation_indices),
            "candidates": fold_rows,
        })

    rows = [
        {
            "rho": float(rho),
            "fold_scores": [float(value) for value in candidate_scores[rho]],
            "mean_feature_edge_discrepancy": float(np.mean(candidate_scores[rho])),
        }
        for rho in rhos
    ]
    selected = choose_rho(rows)
    full_indices = list(range(len(records)))
    full_omse, full_diagnostics = estimate_omse_thresholds(
        cache, full_indices, bit_width=bit_width
    )
    selected_thresholds = anchored_thresholds(
        full_omse, selected["rho"], anchor=1.0
    )
    deployment = apply_activation_thresholds(
        encoder, selected_thresholds, expected_modules=expected_modules
    )
    verification = verify_activation_thresholds_frozen(
        encoder, selected_thresholds, expected_modules=expected_modules
    )
    weight_digest_after = quantlinear_weight_digest(encoder)
    if weight_digest_after != weight_digest_before:
        raise RuntimeError("QuantLinear weights changed during Feature-Edge selection")
    expected_forwards = 160
    if quantized_forward_passes != expected_forwards:
        raise RuntimeError(
            f"Expected {expected_forwards} candidate forwards, got {quantized_forward_passes}"
        )

    threshold_values = np.asarray(list(selected_thresholds.values()), dtype=np.float64)
    deployed_diagnostics = {}
    for name, histograms in cache["histograms"].items():
        deployed_diagnostics[name] = histogram_quantization_error(
            histograms["positive"].sum(axis=0),
            histograms["negative"].sum(axis=0),
            cache["histogram_centers"],
            selected_thresholds[name],
            bit_width=bit_width,
        )
    diagnostics = {
        name: {
            "omse_threshold": float(full_omse[name]),
            "omse_mse": float(full_diagnostics[name]["mse"]),
            "omse_clipping_mse": float(full_diagnostics[name]["clipping_mse"]),
            "omse_rounding_mse": float(full_diagnostics[name]["rounding_mse"]),
            "omse_clipped_count": int(full_diagnostics[name]["clipped_count"]),
            "omse_clipping_ratio": float(full_diagnostics[name]["clipping_ratio"]),
            "selected_threshold": float(selected_thresholds[name]),
            "deployed_mse": float(deployed_diagnostics[name]["mse"]),
            "deployed_clipping_mse": float(deployed_diagnostics[name]["clipping_mse"]),
            "deployed_rounding_mse": float(deployed_diagnostics[name]["rounding_mse"]),
            "deployed_clipped_count": int(deployed_diagnostics[name]["clipped_count"]),
            "deployed_clipping_ratio": float(deployed_diagnostics[name]["clipping_ratio"]),
        }
        for name in full_omse
    }
    return selected_thresholds, {
        "method": "feature_edge_anchored_clipping",
        "protocol_label": f"feature-edge-anchored-calibrated-A{int(bit_width)}",
        "activation_bit_width": int(bit_width),
        "label_free": True,
        "gt_mask_accessed": False,
        "bbox_accessed": False,
        "uses_prompt_encoder": False,
        "uses_mask_decoder": False,
        "uses_heldout_data_for_selection": False,
        "rhos": list(rhos),
        "folds": per_fold,
        "candidate_results": rows,
        "selected": dict(selected),
        "full_data_omse_thresholds": full_omse,
        "selected_thresholds": selected_thresholds,
        "threshold_diagnostics": diagnostics,
        "threshold_summary": {
            "count": int(threshold_values.size),
            "min": float(threshold_values.min()),
            "median": float(np.median(threshold_values)),
            "mean": float(threshold_values.mean()),
            "max": float(threshold_values.max()),
            "non_default_count": int(np.sum(np.abs(threshold_values - 1.0) > 1e-6)),
        },
        "fp32_forward_passes": int(cache["metadata"]["fp32_forward_passes"]),
        "quantized_candidate_forward_passes": int(quantized_forward_passes),
        "backward_passes": 0,
        "deployment_applied": True,
        "deployment": deployment,
        "scale_verification": verification,
        "weight_sha256_before": weight_digest_before,
        "weight_sha256_after": weight_digest_after,
        "weight_unchanged": True,
        "search_elapsed_seconds": float(time.perf_counter() - started),
        "search_peak_gpu_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if torch.cuda.is_available() and torch.device(device).type == "cuda"
            else None
        ),
        "total_calibration_elapsed_seconds": float(
            cache["metadata"]["elapsed_seconds"] + time.perf_counter() - started
        ),
        "cache": cache["metadata"],
    }
