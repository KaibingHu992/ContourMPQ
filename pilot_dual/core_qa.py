"""Pure helpers for exact weight-only mixed-precision accounting."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch


LINEAR_PATHS = ("attn.qkv", "attn.proj", "mlp.lin1", "mlp.lin2")


def encoder_weight_modules(encoder, expected_blocks=12):
    if len(encoder.blocks) != int(expected_blocks):
        raise ValueError(
            f"Expected {expected_blocks} encoder blocks, got {len(encoder.blocks)}"
        )
    modules = {}
    for block_index, block in enumerate(encoder.blocks):
        for path in LINEAR_PATHS:
            module = block
            for component in path.split("."):
                module = getattr(module, component)
            weight = getattr(module, "weight", None)
            if not torch.is_tensor(weight):
                raise TypeError(f"Missing tensor weight: blocks.{block_index}.{path}")
            modules[f"blocks.{block_index}.{path}"] = module
    expected = int(expected_blocks) * len(LINEAR_PATHS)
    if len(modules) != expected:
        raise RuntimeError(f"Expected {expected} weight modules, got {len(modules)}")
    return modules


def controlled_weight_parameters(encoder, expected_blocks=12):
    return {
        f"{name}.weight": module.weight
        for name, module in encoder_weight_modules(
            encoder, expected_blocks=expected_blocks
        ).items()
    }


def block_weight_parameter_counts(encoder, expected_blocks=12):
    """Eq. (7) and Appendix D. Count weights p_g in each projection pair.

    Biases stay in floating point. Attention contributes qkv and proj,
    while the MLP contributes lin1 and lin2. Each pair has one weight bit.
    """
    modules = encoder_weight_modules(encoder, expected_blocks=expected_blocks)
    counts = {}
    for block_index in range(int(expected_blocks)):
        attention = sum(
            modules[f"blocks.{block_index}.{path}"].weight.numel()
            for path in ("attn.qkv", "attn.proj")
        )
        mlp = sum(
            modules[f"blocks.{block_index}.{path}"].weight.numel()
            for path in ("mlp.lin1", "mlp.lin2")
        )
        counts[str(block_index)] = {
            "attn_weight_params": int(attention),
            "mlp_weight_params": int(mlp),
        }
    return counts


def weight_only_average_bits(attention_bits, mlp_bits, parameter_counts):
    """Algorithm 1, line 12. Check sum(p_g * b_g) / sum(p_g) from Eq. (7)."""
    attention_bits = np.asarray(attention_bits, dtype=np.float64)
    mlp_bits = np.asarray(mlp_bits, dtype=np.float64)
    if attention_bits.shape != mlp_bits.shape:
        raise ValueError("attention_bits and mlp_bits must have identical shapes")
    if attention_bits.ndim != 1 or attention_bits.size != len(parameter_counts):
        raise ValueError("Bit vectors must align with block parameter counts")
    weighted_bits = 0.0
    weight_params = 0
    for index in range(attention_bits.size):
        row = parameter_counts[str(index)]
        attention_count = int(row["attn_weight_params"])
        mlp_count = int(row["mlp_weight_params"])
        weighted_bits += attention_count * attention_bits[index]
        weighted_bits += mlp_count * mlp_bits[index]
        weight_params += attention_count + mlp_count
    if weight_params <= 0:
        raise ValueError("Weight-only budget has no parameters")
    return float(weighted_bits / weight_params)


def validate_controlled_fisher(
    fisher,
    controlled_parameters,
    require_nonzero=True,
    negative_tolerance=1e-12,
):
    controlled_parameters = dict(controlled_parameters)
    if set(fisher) != set(controlled_parameters):
        raise RuntimeError("Fisher keys do not match the controlled weight allow-list")
    nonzero = 0
    for name, tensor in fisher.items():
        tensor = tensor.detach()
        parameter = controlled_parameters[name]
        if tensor.shape != parameter.shape:
            raise RuntimeError(f"Fisher shape mismatch for {name}")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all().item():
            raise RuntimeError(f"Invalid Fisher tensor: {name}")
        if tensor.min().item() < -float(negative_tolerance):
            raise RuntimeError(f"Negative Fisher importance: {name}")
        nonzero += int(torch.count_nonzero(tensor).item() > 0)
    if require_nonzero and nonzero != len(controlled_parameters):
        raise RuntimeError(
            f"Expected every controlled Fisher tensor to be nonzero, got "
            f"{nonzero}/{len(controlled_parameters)}"
        )
    return {
        "tensor_count": len(controlled_parameters),
        "finite_count": len(controlled_parameters),
        "nonzero_count": nonzero,
        "negative_tolerance": float(negative_tolerance),
    }


def core_qa_method_digest(
    rho=0.5,
    bit_options=(3, 4, 5),
    target_avg_bits=4.0,
    allocation_unit="block",
):
    payload = {
        "method": "feature_edge_quantized_anchor_bl_fisher",
        "rho": float(rho),
        "importance_anchor": "uniform_w4a4_quantized",
        "controlled_parameters": "encoder_block_linear_weights_only",
        "bit_options": [int(bit) for bit in bit_options],
        "target_avg_bits": float(target_avg_bits),
        "allocation_unit": str(allocation_unit),
        "bias_policy": "fp32_excluded_from_budget",
        "activation_policy": "fixed_a4",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()
