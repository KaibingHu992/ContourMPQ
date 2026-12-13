# Reproduce the full-pool comparisons

Run from the repository root after [installation](reproduction.md). Set the visible CUDA device for the machine you use. Keep the input data, checkpoints and generated results local. Each run needs a fresh output folder. The commands below use the paper's MedSAM ViT-B checkpoint. Add `--dry-run` to an individual `run` command to inspect its arguments.

| Study | Runs and reference | Metrics |
| --- | --- | --- |
| Table 3, ISIC | 5 quantized methods × 3 draws of 2,562 cases. FP32 uses the seed-43 Uniform run's baseline. | Dice, Band F1, surface HD95 |
| Table S3, Polyp | 4 radii × 3 draws of 1,960 cases. The comparison pairs radii 3 and 2 within each draw. | Dice, Band F1, surface HD95 |
| Tables 1 and S2, Polyp | 9 quantized methods × 3 draws of 1,960 cases. FP32 uses the seed-43 split. | Table 1 uses foreground HD95. Table S2 uses surface HD95 and six other metrics. Both use Band F1. |

The runners compute per-case metrics while evaluating masks. The [study reader](../contourmpq/studies.py) reads `<runs>/<name>-seed<seed>/results/results.json` and checks the split, method, bit settings and case identities. It rejects duplicates and missing or non-finite scores. It averages cases within each dataset, then gives equal weight to datasets and draws. Each CSV has per-seed rows and a mean row. FP32 has one contributing draw. The fixed 1,249-case comparison uses a [different surface BF1 scorer](reproduction.md#score-the-saved-masks).

## Table 3, ISIC

Prepare [ISIC 2018](isic.md). Each invocation regenerates and verifies the six manifests in its own output folder. The model is calibrated separately for each draw with 32 images from ISIC. Only the calibration set for that draw is excluded.

~~~bash
set -e
for seed in 43 44 45; do
  for method in uniform global-mse inverse-slope weighted-boundary contourmpq; do
    python -m contourmpq run --dataset isic --method "$method" --seed "$seed" \
      --device cuda:0 --data-root data/ISIC2018 --checkpoint checkpoints/medsam_vit_b.pth \
      --output "runs/isic/$method-seed$seed"
  done
done
python -m contourmpq study isic --runs runs/isic --output runs/isic-summary
~~~

Read `isic.csv`. The original runs reused the same seed-43 FP32 reference across all three draws. The public Uniform runner evaluates FP32 directly. The summary reads only its seed-43 reference. The three Uniform quantized scores still use their respective evaluation pools.

## Appendix D, Table S3

Prepare the [Polyp data](data.md). The radius changes only the probe on the decoder grid. Band F1 always uses radius two on the evaluation grid. The main study fixed radius two before these post-hoc runs. This sensitivity analysis does not establish the development-time search history.

~~~bash
set -e
for seed in 43 44 45; do
  for r in 1 2 3 4; do
    python -m contourmpq run --dataset polyp --method contourmpq --radius "$r" --seed "$seed" \
      --device cuda:0 --data-root data --checkpoint checkpoints/medsam_vit_b.pth \
      --output "runs/radius/r$r-seed$seed"
  done
done
python -m contourmpq study radius --runs runs/radius --output runs/radius-summary
~~~

Read `radius.csv` for the four means and `radius_3_minus_2.csv` for the paired changes. A negative surface HD95 change favors radius three. The 20,000-replicate percentile bootstrap resamples three seeds with replacement. For each sampled seed occurrence it independently resamples the paired differences within each dataset. The per-metric random stream uses the first eight bytes of the SHA-256 digest of `4242:radius=3:subset=full1960:metric=<metric>`, interpreted as an unsigned big-endian integer. NumPy's default generator uses that integer as its seed. This procedure differs from the shared-case bootstrap on the fixed holdout.

## Table 1 and Table S2

The release can run Uniform and ContourMPQ and analyze all rows. The seven adapted methods need their own implementations and result files. The following command expects all 27 quantized runs and the FP32 predictions from Uniform seed 43. It stops if a row is missing.

~~~bash
python -m contourmpq study context --runs runs/context --output runs/context-summary
~~~

The directory names below correspond to the nine quantized rows. For example, the first run belongs in `runs/context/uniform-seed43/results/results.json`. Seeds are 43, 44 and 45. Use `run --method uniform` and `run --method contourmpq` with the default Polyp protocol for the two included runners.

| Directory prefix | Archived setting |
| --- | --- |
| `uniform` | W3/A3, no activation calibration |
| `minmax` | Adapted range observer, 32 calibration batches |
| `percentile` | 99.999% percentile, 32 calibration batches |
| `omse` | PTQ4SAM observer path, W3/A3, AGQ disabled |
| `ptq4sam-s` | PTQ4SAM OMSE with AGQ enabled, 32 calibration batches |
| `saq` | Adapted SAQ-SAM, 32 calibration batches, PAR disabled |
| `ahcq` | Adapted AHCQ-SAM, 32 calibration batches, per-channel calibration before grouping |
| `lampq` | Layer-wise greedy allocator with 32 probe batches, weights 2–8 and fixed A3. Target AvgW3, realized average 2.979485 bits in each archived draw. |
| `contourmpq` | [Algorithm 1](algorithm.md), exact AvgW3/A3, radius two |

The input schema uses the original method names in `RUN_NAMES`, split and calibration seeds, bit metadata and `final_per_case`. Each row contains `dataset`, `case_id` and the named scores. Uniform seed 43 also supplies `baseline_per_case`. ContourMPQ carries its `boundary_displacement` metadata. See [the tests](../tests/test_studies.py) for a small synthetic example. The aggregator writes `context.csv` for Table 1 and `table_s2.csv` for the seven-metric comparison of AHCQ-SAM with ContourMPQ.

## What was verified

Re-aggregating the archived quantized runs and cached seed-43 FP32 references reproduced the published 30 Table 1 values, 18 ISIC values, 14 Table S2 values and 12 Table S3 values at their displayed precision. The radius bootstrap reproduced all three archived intervals. The archive audit used the saved FP32 means. The CLI requires per-case FP32 values for fresh runs.

The original case-level results, images, masks and checkpoints remain external. Re-aggregation checks the analysis of existing runs. Fresh GPU inference may vary with hardware and software.
