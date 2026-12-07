"""Deterministic, label-free activation calibration for Brevitas QuantLinear."""

import math
import time

import numpy as np
import torch


LINEAR_PATHS = ("attn.qkv", "attn.proj", "mlp.lin1", "mlp.lin2")


def _image_encoder(model_or_encoder):
    return getattr(model_or_encoder, "image_encoder", model_or_encoder)


def encoder_linear_modules(model_or_encoder):
    encoder = _image_encoder(model_or_encoder)
    modules = {}
    for block_index, block in enumerate(encoder.blocks):
        modules[f"blocks.{block_index}.attn.qkv"] = block.attn.qkv
        modules[f"blocks.{block_index}.attn.proj"] = block.attn.proj
        modules[f"blocks.{block_index}.mlp.lin1"] = block.mlp.lin1
        modules[f"blocks.{block_index}.mlp.lin2"] = block.mlp.lin2
    return modules


def _absolute_percentile(tensor, percentile):
    values = tensor.detach().rename(None).abs().float().reshape(-1)
    if values.numel() == 0:
        raise ValueError("Cannot calibrate from an empty activation tensor")
    rank = max(1, min(values.numel(), int(math.ceil(percentile * values.numel() / 100.0))))
    return float(torch.kthvalue(values, rank).values.item())


def _aggregate(values, mode):
    if not values:
        raise ValueError("No activation observations were collected")
    array = np.asarray(values, dtype=np.float64)
    if mode == "mean":
        return float(array.mean())
    if mode == "median":
        return float(np.median(array))
    raise ValueError(f"Unsupported activation-stat aggregation: {mode}")


@torch.no_grad()
def collect_activation_thresholds(
    model_or_encoder,
    loader,
    device,
    max_batches=32,
    percentile=99.999,
    aggregation="mean",
    expected_modules=48,
):
    """Collect one per-batch input percentile for every encoder Linear layer."""
    if max_batches <= 0:
        raise ValueError("max_batches must be positive")
    if not 0.0 < float(percentile) <= 100.0:
        raise ValueError("percentile must be in (0, 100]")

    encoder = _image_encoder(model_or_encoder)
    modules = encoder_linear_modules(encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} encoder Linear modules, found {len(modules)}"
        )
    observations = {name: [] for name in modules}
    handles = []

    def make_hook(name):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise ValueError(f"Missing tensor input for activation module {name}")
            observations[name].append(_absolute_percentile(inputs[0], float(percentile)))
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    encoder.eval()
    started = time.perf_counter()
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batches = 0
    samples = 0
    try:
        loader_iterator = iter(loader)
        for _ in range(int(max_batches)):
            try:
                batch = next(loader_iterator)
            except StopIteration:
                break
            if "image" not in batch:
                raise KeyError("Activation calibration batches must contain only a required 'image' input")
            images = batch["image"].to(device)
            encoder(images)
            batches += 1
            samples += int(images.shape[0])
            del images
    finally:
        for handle in handles:
            handle.remove()

    if batches == 0:
        raise ValueError("Activation calibration loader produced no batches")
    missing = [name for name, values in observations.items() if len(values) != batches]
    if missing:
        raise RuntimeError(
            f"Activation hooks did not fire exactly once per batch for: {missing[:5]}"
        )

    thresholds = {
        name: _aggregate(values, aggregation)
        for name, values in observations.items()
    }
    invalid = [
        name for name, value in thresholds.items()
        if not np.isfinite(value) or value <= 0.0
    ]
    if invalid:
        raise RuntimeError(f"Invalid activation thresholds for: {invalid[:5]}")

    threshold_values = np.asarray(list(thresholds.values()), dtype=np.float64)
    elapsed = time.perf_counter() - started
    peak_memory = None
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        peak_memory = int(torch.cuda.max_memory_allocated(device))
    metadata = {
        "method": "fp32_input_absolute_percentile",
        "protocol_label": "fp32-percentile-calibrated-activation",
        "label_free": True,
        "gt_mask_accessed": False,
        "batch_fields_accessed": ["image"],
        "batches": int(batches),
        "samples": int(samples),
        "forward_passes": int(batches),
        "backward_passes": 0,
        "percentile": float(percentile),
        "aggregation": aggregation,
        "module_count": len(thresholds),
        "observations_per_module": int(batches),
        "cached_scalar_count": int(len(thresholds) * batches),
        "cached_bytes_float64": int(len(thresholds) * batches * 8),
        "elapsed_seconds": float(elapsed),
        "peak_memory_bytes": peak_memory,
        "threshold_summary": {
            "min": float(threshold_values.min()),
            "median": float(np.median(threshold_values)),
            "mean": float(threshold_values.mean()),
            "max": float(threshold_values.max()),
            "non_default_count": int(np.sum(np.abs(threshold_values - 1.0) > 1e-6)),
        },
        "thresholds": {name: float(value) for name, value in thresholds.items()},
    }
    return thresholds, metadata


def _input_scaling_impl(module):
    try:
        return (
            module.input_quant
            .fused_activation_quant_proxy
            .tensor_quant
            .scaling_impl
        )
    except AttributeError as exc:
        raise ValueError(
            f"Module {type(module).__name__} has no supported Brevitas input scaling implementation"
        ) from exc


@torch.no_grad()
def set_quantlinear_activation_threshold(module, threshold):
    value = float(threshold)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"Activation threshold must be finite and positive, got {threshold}")
    scaling_impl = _input_scaling_impl(module)
    if not torch.is_tensor(getattr(scaling_impl, "value", None)):
        raise ValueError("Brevitas input scaling implementation has no tensor value")
    scaling_impl.value.copy_(
        torch.as_tensor(value, device=scaling_impl.value.device, dtype=scaling_impl.value.dtype)
    )
    buffer = getattr(scaling_impl, "buffer", None)
    if torch.is_tensor(buffer):
        buffer.copy_(torch.as_tensor(value, device=buffer.device, dtype=buffer.dtype))
    collect_stats_steps = getattr(scaling_impl, "collect_stats_steps", None)
    if collect_stats_steps is not None and hasattr(scaling_impl, "counter"):
        scaling_impl.counter = int(collect_stats_steps) + 1
    return value


@torch.no_grad()
def apply_activation_thresholds(model_or_encoder, thresholds, expected_modules=48):
    modules = encoder_linear_modules(model_or_encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} deployed Linear modules, found {len(modules)}"
        )
    expected_names = set(modules)
    supplied_names = set(thresholds)
    if expected_names != supplied_names:
        missing = sorted(expected_names - supplied_names)
        extra = sorted(supplied_names - expected_names)
        raise ValueError(
            f"Activation threshold keys do not match deployed modules; missing={missing[:5]}, extra={extra[:5]}"
        )

    applied = {}
    for name, module in modules.items():
        applied[name] = set_quantlinear_activation_threshold(module, thresholds[name])
    values = np.asarray(list(applied.values()), dtype=np.float64)
    return {
        "applied_count": len(applied),
        "threshold_summary": {
            "min": float(values.min()),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "max": float(values.max()),
            "non_default_count": int(np.sum(np.abs(values - 1.0) > 1e-6)),
        },
    }


@torch.no_grad()
def verify_activation_thresholds_frozen(
    model_or_encoder, thresholds, expected_modules=48, atol=1e-6,
):
    modules = encoder_linear_modules(model_or_encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} deployed Linear modules, found {len(modules)}"
        )
    if set(modules) != set(thresholds):
        raise ValueError("Activation threshold keys do not match deployed modules")
    differences = {}
    buffer_differences = {}
    runtime_stats_frozen = {}
    for name, expected in thresholds.items():
        scaling_impl = _input_scaling_impl(modules[name])
        actual = float(scaling_impl.value.detach().item())
        differences[name] = abs(actual - float(expected))
        buffer = getattr(scaling_impl, "buffer", None)
        if torch.is_tensor(buffer):
            buffer_differences[name] = abs(float(buffer.detach().item()) - float(expected))
        collect_stats_steps = getattr(scaling_impl, "collect_stats_steps", None)
        counter = getattr(scaling_impl, "counter", None)
        if collect_stats_steps is not None and counter is not None:
            runtime_stats_frozen[name] = int(counter) > int(collect_stats_steps)
    max_difference = max(differences.values(), default=0.0)
    max_buffer_difference = max(buffer_differences.values(), default=0.0)
    unfrozen = [name for name, frozen in runtime_stats_frozen.items() if not frozen]
    if max(max_difference, max_buffer_difference) > float(atol) or unfrozen:
        offenders = sorted(differences.items(), key=lambda item: item[1], reverse=True)
        raise RuntimeError(
            f"Activation thresholds changed or runtime stats remain active; "
            f"max value difference={max_difference}, max buffer difference={max_buffer_difference}, "
            f"unfrozen={unfrozen[:5]}, offenders={offenders[:5]}"
        )
    return {
        "verified": True,
        "module_count": len(differences),
        "atol": float(atol),
        "max_absolute_difference": float(max_difference),
        "max_buffer_difference": float(max_buffer_difference),
        "runtime_stats_frozen_count": int(sum(runtime_stats_frozen.values())),
    }
