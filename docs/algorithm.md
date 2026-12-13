# From Algorithm 1 to the implementation

The default ContourMPQ run implements Algorithm 1 on page 4. The references below use the paper's equation numbers and the source names in this release. Start with the [matched run command](reproduction.md) or append `--dry-run` to see the full argument list without loading the checkpoint.

| Paper step | Implementation | What to check |
| --- | --- | --- |
| Inputs and Appendix D | [CLI](../contourmpq/__main__.py) and [build_loaders](../pilot_dual/quant_bl_marginal.py#L1388) | `--method contourmpq` selects `boundary_only_probe`. The probe reads 32 images in balanced order. Calibration and evaluation use tight ground-truth boxes with zero random shift. |
| Line 1, Eq. (5) | [collect_displacement_probe_cache](../pilot_dual/quant_bl_marginal.py#L2560) and [build_pseudo_boundary_band](../pilot_dual/quant_bl_marginal.py#L2318) | Cache the prompted FP32 decoder logits. Threshold at zero. Replicate-pad the mask and take the difference of square dilation and erosion at radius two. This band lives on the 256 × 256 decoder grid. |
| Lines 2–4 | [compute_block_displacement_costs](../pilot_dual/quant_bl_marginal.py#L2690), [_swap_block_group_with_quant](../pilot_dual/quant_bl_marginal.py#L2183) and [_make_quantlinear_like](../pilot_dual/quant_bl_marginal.py#L2151) | Each of 12 blocks supplies an attention pair and an MLP pair. Try seven candidate widths from 2 through 8. For each of the 168 trials replace only that pair, using the final per-tensor Brevitas operators with fixed A3. |
| Line 5, Eq. (5) | [_compute_displacement_probe_values](../pilot_dual/quant_bl_marginal.py#L2654) and [_boundary_only_cost](../pilot_dual/quant_bl_marginal.py#L2406) | Reuse the same images, prompts and FP32 support. Average squared logit differences within each image's band, then average over images. An empty band uses the full grid for that image. |
| Lines 6–7 | [_restore_swapped_modules](../pilot_dual/quant_bl_marginal.py#L2215) and [trial cleanup](../pilot_dual/quant_bl_marginal.py#L2761) | Restore both modules in a `finally` block. Verify restoration and compare the encoder digest before and after all probes. |
| Lines 8–9, Eq. (6) | [enforce_nonincreasing_costs](../pilot_dual/quant_bl_marginal.py#L755) | The last dimension orders bits from low to high. A reverse sweep replaces each cost by its suffix maximum. Since each group has its own row, the implementation can apply this step to all rows together. |
| Line 10, Eq. (7) | [block_weight_parameter_counts](../pilot_dual/core_qa.py#L45) and [dp_block_allocation](../pilot_dual/quant_bl_marginal.py#L988) | Count only projection weights. Scale each group size and the total bit budget by the same greatest common divisor. At each reachable budget keep the cheapest prefix and use the bit tuple to break ties. The AvgW3 target is feasible because all groups can take three bits. |
| Line 11 | [replace_encoder](../pilot_dual/quant_bl_marginal.py#L3819) | Apply the chosen widths jointly. Each block shares a width across qkv/proj and another across lin1/lin2. The patch embedding, neck, prompt encoder and mask decoder stay in floating point. |
| Line 12 | [Result record](../pilot_dual/quant_bl_marginal.py#L5636) and [weight accounting](../pilot_dual/core_qa.py) | Keep the group map, raw and adjusted costs, probe checks and realized weighted average. Inspect `results/results.json` inside the run directory. |

## Compare the scoring rules

In the matched experiment the four MPQ variants share Cal32, the same candidate bits, fixed A3, the suffix maximum and the parameter-weighted DP. The Uniform reference applies three bits to every selected projection without solving an allocation problem.

| CLI method | Probe option | Spatial score in the experiment |
| --- | --- | --- |
| `contourmpq` | `boundary_only_probe` | Equal weight within the radius-two FP32 band |
| `global-mse` | `output_mse_probe` | Equal weight over the full grid |
| `inverse-slope` | `bl_displacement_probe` | Radius-two band, Sobel gradient, per-image floor quantile 0.05, minimum 1e-6 and boundary-only fallback |
| `weighted-boundary` | `bl_output_probe` | Full-grid sigmoid curvature with boundary weight 4, foreground weight 0.25 and probability threshold 0.5 |

[CPU tests](../tests/test_boundary_displacement_probe.py) cover empty bands, restoration, the monotone envelope, and a small exact allocation. [Full-pool studies](studies.md) explain which evaluation metric and reference split belong to each table.
