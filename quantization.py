# -*- coding: utf-8 -*-
"""
Fisher-guided mixed-precision bit-width allocation.

Replaces MedCore's binary pruning masks (0/1) with per-block bit-width
assignments derived from boundary Fisher sensitivity scores.

Core idea (combining MoE-Quant + FIT insights):
  - High Q_g (sensitive) components → higher bit-width
  - Low  Q_g (robust)   components → lower  bit-width
  - Budget constraint: total bits must not exceed a given budget

Bit-width allocation follows HAWQ-V3 (Dong et al., NeurIPS 2021):
  1. Log-scale normalization of sensitivity scores → proportional bit
     assignment (log-scale prevents extreme score ranges from compressing
     most components into the lowest bit-width).
  2. Snap continuous targets to the nearest valid bit-width.
  3. Enforce bit budget via greedy downgrade: always reduce the least
     sensitive component first (HAWQ-V3 Section 3.2).

References:
  - HAWQ-V3 (Dong et al., NeurIPS 2021): Hessian trace → sensitivity-ratio
    greedy bit allocation with budget constraint
  - MoE Quant (Xie et al., ACL 2025 Findings): Fisher trace → channel-level
    bit allocation with sensitivity score S_c = α*(K_c*V_c) + (1-α)*O_c
  - FIT (Zandonati et al., 2022): Fisher trace as MPQ sensitivity metric
  - SqueezeLLM (Kim et al., ICML 2024): Fisher-weighted k-means + sparse
    sensitive value extraction
"""

import numpy as np
from typing import List, Tuple, Optional, Dict


# ---------------------------------------------------------------------------
# Sensitivity metrics (MoE-Quant inspired, no gradient computation needed)
# ---------------------------------------------------------------------------

def compute_channel_sensitivity(
    weight: np.ndarray,
    fisher: np.ndarray,
    alpha: float = 0.5,
    outlier_tau: float = 3.0,
) -> np.ndarray:
    """
    Per-output-channel sensitivity combining Fisher trace approximation
    with condition number and outlier ratio.

    Reference: MoE-Quant Eq. (S_c = alpha * T_c + (1-alpha) * O_c)

    Args:
        weight: (out_features, in_features) weight matrix as numpy.
        fisher: (out_features, in_features) diagonal Fisher values.
        alpha: balance between theoretical (Fisher+condition) and
               empirical (outlier) components.
        outlier_tau: IQR multiplier for outlier detection.

    Returns:
        sensitivity: (out_features,) float32 per-channel sensitivity.
    """
    n_channels = weight.shape[0]

    # --- Theoretical component: Fisher trace * condition number ---
    # V_c = var(w_c) / mean(var(w_:))  (Fisher trace proxy, MoE-Quant)
    channel_vars = np.var(weight, axis=1)                        # (out,)
    mean_var = channel_vars.mean() + 1e-12
    V_c = channel_vars / mean_var                                 # (out,)

    # K_c = ||w_c||^2 / min_j ||w_j||^2  (condition number proxy)
    channel_norms_sq = np.sum(weight ** 2, axis=1)                # (out,)
    min_norm_sq = channel_norms_sq.min() + 1e-12
    K_c = channel_norms_sq / min_norm_sq                          # (out,)

    T_c = K_c * V_c                                               # (out,)

    # --- Empirical component: outlier ratio ---
    # O_c = fraction of weights in channel c exceeding IQR threshold
    q1 = np.percentile(weight, 25, axis=1)                       # (out,)
    q3 = np.percentile(weight, 75, axis=1)                       # (out,)
    iqr = q3 - q1 + 1e-12
    lower = q1 - outlier_tau * iqr                                # (out,)
    upper = q3 + outlier_tau * iqr                                # (out,)
    outlier_count = np.sum(
        (weight < lower[:, None]) | (weight > upper[:, None]),
        axis=1,
    )                                                              # (out,)
    O_c = outlier_count / weight.shape[1]                         # (out,)

    # --- Combined sensitivity ---
    # Normalize T_c and O_c to [0, 1] before combining
    T_c_norm = T_c / (T_c.max() + 1e-12)
    O_c_norm = O_c / (O_c.max() + 1e-12)
    S_c = alpha * T_c_norm + (1.0 - alpha) * O_c_norm            # (out,)

    return S_c.astype(np.float32)


# ---------------------------------------------------------------------------
# Bit-width allocation
# ---------------------------------------------------------------------------

def allocate_bitwidth_from_sensitivity(
    scores: np.ndarray,
    bit_options: List[int] = None,
    total_bit_budget: Optional[float] = None,
    per_block: bool = True,
    num_blocks: int = 12,
    items_per_block: int = 12,
    protected_blocks: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Map Fisher sensitivity scores to per-component bit-widths.

    Higher sensitivity → higher bit-width (more precision for important
    components); lower sensitivity → lower bit-width (aggressive
    compression for robust components).

    Args:
        scores: (num_blocks * items_per_block,) Fisher sensitivity Q_g.
                Higher = more sensitive = needs more bits.
        bit_options: available bit-widths, sorted low→high.
                     Default [2, 4, 6, 8].
        total_bit_budget: if set, constrain total bits across all
                          components (simple greedy allocation).
        per_block: if True, allocate bit-widths independently within
                   each block; if False, allocate globally.
        num_blocks: number of transformer blocks.
        items_per_block: number of items (heads or neurons) per block.
        protected_blocks: list of block indices that must use the highest
                          bit-width (never compressed). Default None.

    Returns:
        bitwidths: (num_blocks * items_per_block,) int32 bit-width per item.
    """
    if bit_options is None:
        bit_options = [2, 4, 6, 8]
    bit_options = sorted(bit_options)
    n = len(scores)
    bitwidths = np.full(n, bit_options[0], dtype=np.int32)

    n_levels = len(bit_options)

    # ------------------------------------------------------------------
    # HAWQ-V3 style: sensitivity-ratio proportional allocation + greedy
    # budget enforcement (Dong et al., NeurIPS 2021).
    #
    # Step 1: Map sensitivity scores to bit-widths proportionally.
    #         Using log-scale normalization so that extreme score ranges
    #         don't compress most components into the lowest bit-width.
    #         b_i^* = min_bw + (max_bw - min_bw) * (log S_i - log S_min)
    #                                                   / (log S_max - log S_min)
    # Step 2: Snap each continuous b_i^* to the nearest valid bit-width.
    # Step 3: Enforce bit budget via greedy downgrade (HAWQ-V3 Sec 3.2):
    #         always reduce the least sensitive component first.
    # ------------------------------------------------------------------
    if n_levels > 1:
        s_min = scores.min()
        s_max = scores.max()

        if s_max - s_min < 1e-12:
            # All scores identical — assign middle bit-width
            bitwidths[:] = bit_options[len(bit_options) // 2]
        else:
            min_bw, max_bw = float(bit_options[0]), float(bit_options[-1])

            # Log-scale mapping: preserves relative differences even when
            # scores span several orders of magnitude
            log_scores = np.log(scores + 1e-30)
            log_min = np.log(s_min + 1e-30)
            log_max = np.log(s_max + 1e-30)
            log_range = log_max - log_min + 1e-30
            norm = (log_scores - log_min) / log_range          # (n,) in [0,1]

            target_bits = min_bw + (max_bw - min_bw) * norm    # continuous

            # Snap to nearest valid bit-width
            bw_arr = np.array(bit_options, dtype=np.float32)
            for i in range(n):
                dists = np.abs(bw_arr - target_bits[i])
                bitwidths[i] = int(bw_arr[np.argmin(dists)])

    # Enforce protected blocks first (before budget computation)
    protected_set = set()
    if protected_blocks is not None and per_block:
        max_bit = bit_options[-1]
        for b in protected_blocks:
            start = b * items_per_block
            end = start + items_per_block
            if end <= n:
                bitwidths[start:end] = max_bit
                for i in range(start, end):
                    protected_set.add(i)

    # Budget constraint (HAWQ-V3 greedy downgrade)
    # Budget accounts for protected blocks' fixed bit cost.
    if n_levels > 1:
        if total_bit_budget is not None:
            budget = total_bit_budget
        else:
            # Protected blocks use max_bit; non-protected use mean
            n_protected_items = len(protected_set)
            n_free = n - n_protected_items
            budget = (float(np.mean(bit_options)) * n_free
                      + float(bit_options[-1]) * n_protected_items)

        current_total = float(bitwidths.sum())
        if current_total > budget:
            sorted_idx = np.argsort(scores)  # ascending: least sensitive first
            for idx in sorted_idx:
                if current_total <= budget:
                    break
                if idx in protected_set:
                    continue
                bw_pos = bit_options.index(int(bitwidths[idx]))
                if bw_pos > 0:
                    new_bw = bit_options[bw_pos - 1]
                    current_total -= (int(bitwidths[idx]) - new_bw)
                    bitwidths[idx] = new_bw

    return bitwidths


def allocate_block_bitwidths(
    block_sensitivity: np.ndarray,
    bit_options: List[int] = None,
    total_bit_budget: Optional[float] = None,
) -> np.ndarray:
    """
    Map per-block Fisher sensitivity to per-block bit-widths.

    This is a coarser version of allocate_bitwidth_from_sensitivity
    that operates at the block level. Useful when the linear layer
    cannot be split per-head (e.g., combined QKV projection).

    Args:
        block_sensitivity: (num_blocks,) Fisher sensitivity per block.
        bit_options: available bit-widths.
        total_bit_budget: optional budget constraint.

    Returns:
        block_bits: (num_blocks,) int32 bit-width per block.
    """
    if bit_options is None:
        bit_options = [2, 4, 6, 8]
    # Treat each block as a single item
    return allocate_bitwidth_from_sensitivity(
        scores=block_sensitivity,
        bit_options=bit_options,
        total_bit_budget=total_bit_budget,
        per_block=False,
        num_blocks=1,
        items_per_block=len(block_sensitivity),
    )


# ---------------------------------------------------------------------------
# Bit-width summarization
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Quantization-specific metrics
# ---------------------------------------------------------------------------

def compute_sqnr(weight: np.ndarray, weight_q: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio in dB.

    SQNR = 10 * log10(||w||^2 / ||w - Q(w)||^2)
    Higher is better; 40 dB ≈ 6-bit, 30 dB ≈ 4-bit quality.
    """
    signal_power = np.sum(weight ** 2)
    noise_power = np.sum((weight - weight_q) ** 2)
    if noise_power < 1e-30:
        return float('inf')
    return float(10.0 * np.log10(signal_power / noise_power))


def compute_per_layer_sqnr(weight: np.ndarray, weight_q: np.ndarray,
                            axis: int = 0) -> np.ndarray:
    """Per-output-channel SQNR. Returns (out_features,) array in dB."""
    sig = np.sum(weight ** 2, axis=axis)
    noise = np.sum((weight - weight_q) ** 2, axis=axis)
    noise = np.maximum(noise, 1e-30)
    return 10.0 * np.log10(np.maximum(sig, 1e-30) / noise).astype(np.float32)


def fake_quantize_per_channel(weight: np.ndarray, n_bits: int,
                               symmetric: bool = True) -> np.ndarray:
    """Fake uniform quantization per output channel (axis=0).

    Returns de-quantized weights (same shape as input).
    """
    if n_bits >= 16:
        return weight.copy()
    n_levels = 2 ** (n_bits - 1) - 1 if symmetric else 2 ** n_bits - 1
    if symmetric:
        w_max = np.max(np.abs(weight), axis=1, keepdims=True) + 1e-10
        scale = w_max / n_levels
        w_int = np.clip(np.round(weight / scale), -n_levels, n_levels)
        return w_int * scale
    else:
        w_min = np.min(weight, axis=1, keepdims=True)
        w_max = np.max(weight, axis=1, keepdims=True)
        scale = (w_max - w_min) / (2 ** n_bits - 1 + 1e-10)
        zero_point = np.round(-w_min / scale)
        w_int = np.clip(np.round(weight / scale) + zero_point, 0, 2 ** n_bits - 1)
        return (w_int - zero_point) * scale


def fake_quantize_per_tensor(weight: np.ndarray, n_bits: int,
                              symmetric: bool = True) -> np.ndarray:
    """Fake uniform quantization with a single scale for the entire tensor.

    Appropriate for bias vectors where per-channel quantization is
    not meaningful (each element is a separate scalar, not a channel).
    """
    if n_bits >= 16:
        return weight.copy()
    n_levels = 2 ** (n_bits - 1) - 1 if symmetric else 2 ** n_bits - 1
    if symmetric:
        w_max = np.max(np.abs(weight)) + 1e-10
        scale = w_max / n_levels
        w_int = np.clip(np.round(weight / scale), -n_levels, n_levels)
        return w_int * scale
    else:
        w_min = np.min(weight)
        w_max = np.max(weight)
        scale = (w_max - w_min) / (2 ** n_bits - 1 + 1e-10)
        zero_point = np.round(-w_min / scale)
        w_int = np.clip(np.round(weight / scale) + zero_point, 0, 2 ** n_bits - 1)
        return (w_int - zero_point) * scale


def compute_quant_stats(
    head_bits: np.ndarray,
    neuron_bits: np.ndarray,
    num_blocks: int = 12,
    num_heads: int = 12,
    mlp_dim: int = 3072,
    embed_dim: int = 768,
    fp32_model_size_bytes: Optional[int] = None,
    block_info: Optional[list] = None,
) -> Dict:
    """Compute quantization-specific metrics for Table 1 reporting.

    Args:
        block_info: Optional list of per-block dicts with keys
            'num_heads', 'mlp_hidden', 'dim', 'head_dim'.
            Required for TinyViT (heterogeneous blocks).
            For uniform ViT, pass None to use num_heads/mlp_dim/embed_dim.

    Returns dict with:
        avg_bits_per_param: weighted average bit-width
        model_size_mb: quantized model size in MB
        compression_ratio: FP32 size / quantized size
        bops_G: Bit Operations in Giga-BOPs
        head_bits_per_level: bit-width distribution for heads
        neuron_bits_per_level: bit-width distribution for neurons
        effective_params_M: effective parameter count (sum of bits/32)
    """
    # Compute per-param bit vectors and total params
    head_dim = embed_dim // num_heads  # fallback for uniform ViT
    if block_info is not None:
        # TinyViT: heterogeneous blocks — compute per-head/neuron param counts
        head_param_counts = []  # params per head, in same order as head_bits
        neuron_param_counts = []
        for bi in block_info:
            hd, dim, nh = bi["head_dim"], bi["dim"], bi["num_heads"]
            mlp_h = bi["mlp_hidden"]
            head_param_counts.extend([4 * hd * dim + 3 * hd] * nh)
            neuron_param_counts.extend([2 * dim + 1] * mlp_h)
        head_param_counts = np.array(head_param_counts, dtype=np.float64)
        neuron_param_counts = np.array(neuron_param_counts, dtype=np.float64)
        total_head_params = int(head_param_counts.sum())
        total_neuron_params = int(neuron_param_counts.sum())
        total_quant_params = total_head_params + total_neuron_params
        total_params_bits = int(
            (head_bits.astype(np.float64) * head_param_counts).sum() +
            (neuron_bits.astype(np.float64) * neuron_param_counts).sum()
        )
    else:
        # Uniform ViT
        params_per_head = 4 * head_dim * embed_dim + 3 * head_dim
        params_per_neuron = 2 * embed_dim + 1
        total_head_params = len(head_bits) * params_per_head
        total_neuron_params = len(neuron_bits) * params_per_neuron
        total_quant_params = total_head_params + total_neuron_params
        total_params_bits = int(
            (head_bits.astype(np.float64) * params_per_head).sum() +
            (neuron_bits.astype(np.float64) * params_per_neuron).sum()
        )

    # Avg bits per param
    avg_bits = float(total_params_bits / max(total_quant_params, 1))

    # Model size: quantized params + non-quantizable params (FP32)
    quant_size_bytes = total_params_bits / 8  # bits → bytes
    if fp32_model_size_bytes is not None:
        non_quant_size = fp32_model_size_bytes - total_quant_params * 4
        non_quant_size = max(non_quant_size, 0)
    else:
        non_quant_size = 0
    model_size_mb = float((quant_size_bytes + non_quant_size) / 1e6)
    fp32_size_mb = float((fp32_model_size_bytes or total_quant_params * 4) / 1e6)
    compression_ratio = fp32_size_mb / max(model_size_mb, 1e-10)

    # BOPs: Bit Operations = MACs × weight_bits × activation_bits
    # Supports heterogeneous blocks (TinyViT) via block_info.
    if block_info is not None:
        # Per-block BOPs with actual head/neuron counts
        head_bops_total = 0.0
        neuron_bops_total = 0.0
        h_offset = n_offset = 0
        for bi in block_info:
            nh = bi["num_heads"]
            hd = bi["head_dim"]
            dim = bi["dim"]
            mlp_h = bi["mlp_hidden"]
            avg_h_bits = head_bits[h_offset:h_offset + nh].mean()
            avg_n_bits = neuron_bits[n_offset:n_offset + mlp_h].mean()
            head_bops_total += avg_h_bits * 8.0 * 2 * nh * hd * dim * 2
            neuron_bops_total += avg_n_bits * 8.0 * 2 * mlp_h * dim * 2
            h_offset += nh
            n_offset += mlp_h
        bops_G = (head_bops_total + neuron_bops_total) / 1e9
    else:
        # Uniform ViT: reshape works because all blocks have same size
        head_bops = float(
            (head_bits.reshape(num_blocks, -1).mean(axis=1) *
             8.0
             * 2 * num_heads * head_dim * embed_dim * 2
            ).sum()
        )
        neuron_bops = float(
            (neuron_bits.reshape(num_blocks, -1).mean(axis=1) *
             8.0
             * 2 * mlp_dim * embed_dim * 2
            ).sum()
        )
        bops_G = (head_bops + neuron_bops) / 1e9

    # Bit-width distribution
    head_dist = {int(b): int((head_bits == b).sum()) for b in sorted(set(head_bits))}
    neuron_dist = {int(b): int((neuron_bits == b).sum()) for b in sorted(set(neuron_bits))}

    # Effective params (in millions)
    effective_params_M = total_params_bits / 32.0 / 1e6

    return {
        "avg_bits_per_param": round(avg_bits, 3),
        "model_size_mb": round(model_size_mb, 2),
        "fp32_model_size_mb": round(fp32_size_mb, 2),
        "compression_ratio": round(compression_ratio, 2),
        "bops_G": round(bops_G, 2),
        "effective_params_M": round(effective_params_M, 3),
        "head_bits_per_level": head_dist,
        "neuron_bits_per_level": neuron_dist,
        "total_quant_params": total_quant_params,
        "total_params_bits": int(total_params_bits),
    }


def bitwidth_summary(
    head_bits: np.ndarray,
    neuron_bits: np.ndarray,
    num_blocks: int = 12,
    num_heads: int = 12,
) -> Dict:
    """Return summary statistics for a bit-width allocation."""
    mlp_dim = len(neuron_bits) // num_blocks
    return {
        "head_bits_mean": float(head_bits.mean()),
        "head_bits_std": float(head_bits.std()),
        "head_bits_per_level": {
            int(b): int((head_bits == b).sum()) for b in sorted(set(head_bits))
        },
        "neuron_bits_mean": float(neuron_bits.mean()),
        "neuron_bits_std": float(neuron_bits.std()),
        "neuron_bits_per_level": {
            int(b): int((neuron_bits == b).sum()) for b in sorted(set(neuron_bits))
        },
        "total_head_params_bits": int(
            sum(head_bits[l * num_heads + h] * 4 * 64 * 768
                for l in range(num_blocks) for h in range(num_heads))
        ),
        "total_neuron_params_bits": int(
            (neuron_bits * 2 * 768).sum()  # each neuron: lin1+lin2 weights
        ),
        "avg_bits_per_param": float(
            (head_bits.astype(np.float64).sum() * 4 * 64 * 768
             + neuron_bits.astype(np.float64).sum() * 2 * 768)
            / (len(head_bits) * 4 * 64 * 768 + len(neuron_bits) * 2 * 768)
        ),
    }
