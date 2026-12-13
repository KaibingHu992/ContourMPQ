<div align="center">

# ContourMPQ

**Boundary-Localized Output Probes for Mixed-Precision Quantization of MedSAM**

**Paper authors**

**Kaibing Hu** · **Cenwei Zhang** · **Lei You**

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)
[![CI](https://github.com/KaibingHu992/ContourMPQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KaibingHu992/ContourMPQ/actions/workflows/ci.yml)
[![Preprint link pending](https://img.shields.io/badge/Preprint-link%20pending-lightgrey)](#citation-and-attribution)

[Method](#method) · [Artifact coverage](#artifact-coverage) · [Quick start](#quick-start) · [Polyp results](#polyp-results) · [Reproduction guide](docs/reproduction.md) · [Algorithm 1 in code](docs/algorithm.md) · [Full-pool studies](docs/studies.md)

</div>

## Method

ContourMPQ allocates weight bits across the attention and MLP groups of MedSAM ViT-B. It scores each group-bit candidate with the deployment quantizer and uses the resulting costs to select a bit allocation.

![Figure 1 from the ContourMPQ preprint](paper/figures/contourmpq-overview.png)

- **Boundary-localized probe.** On each calibration image, measure the isolated probe's squared logit change $(\Delta s_{g,b})^2$ in a radius-2 band around the FP32 prediction. Average over pixels in the band and then over images to get $C_g(b)$. Use the full grid when the band is empty.
- **Monotone cost envelope.** Use $\overline C_g(b)=\max_{b'\ge b}C_g(b')$ over the candidate bits to correct reversals in the measured cost.
- **Exact allocation.** Dynamic programming minimizes $\sum_g\overline C_g(b_g)$ subject to $\sum_g p_gb_g=3\sum_g p_g$, where $p_g$ counts the quantized weights in group $g$. Activations use three bits.

The matched AvgW3/A3 study holds the quantizer and calibration data fixed while comparing boundary-localized, global MSE, inverse-slope, and soft boundary-weighted scores. Uniform W3/A3 and FP32 MedSAM provide fixed references.

## Artifact coverage

The [paper replay](paper/README.md) uses released aggregate CSVs. The [CUDA reproduction guide](docs/reproduction.md) takes external data and the MedSAM checkpoint through quantization, mask scoring, and statistical aggregation for the matched Polyp study.

| Paper artifact | Released replay or asset | End-to-end route |
| --- | --- | --- |
| Figure 1 · method overview | Original artwork rendered above | Static paper artwork |
| Figure 2 · probe visualization | Shown in the manuscript | Selected FP32 and probe traces are pending |
| Figure 3 · qualitative comparison | Shown in the manuscript | Selected case predictions and adapted-baseline inputs are pending |
| Table 1 · 1,960-case low-bit comparison | [Per-draw settings and aggregation](docs/studies.md) | Uniform and ContourMPQ runners included. The other seven adapted methods require external runs. |
| Table 2 · matched Polyp comparison | LaTeX table from released statistics | Matched CUDA runs, then `score` → `summarize` → `paper` |
| Table 3 · Polyp block | LaTeX table with all 54 Polyp metric cells | Same matched Polyp pipeline |
| Table 3 · ISIC block | [Inputs and three Cal32 splits](docs/isic.md) | [Five quantized methods and the FP32 reference](docs/studies.md) with `run --dataset isic` and `study isic` |
| Figures 4–5 · paired effects | Original PGFPlots figures with all 12 draw values | Same matched Polyp pipeline |
| Appendix · 1,249-case paired intervals | LaTeX table from released statistics | Same matched Polyp pipeline |
| Appendix · Table S2 | [Contextual comparison](docs/studies.md) | `study context` aggregates per-case results, including the externally run adapted baselines. |
| Appendix · Table S3 | [Post-hoc radius study](docs/studies.md) | `run --radius` and `study radius` reproduce the four radii and the paired radius-three versus radius-two intervals. |

## Quick start

Use Python 3.12 and `--dry-run` to inspect a single Cal32 command before preparing the CUDA environment and data.

~~~bash
git clone https://github.com/KaibingHu992/ContourMPQ.git
cd ContourMPQ
python -m contourmpq run --dry-run \
  --method contourmpq --seed 43 --device cuda:0 \
  --data-root data --checkpoint checkpoints/medsam_vit_b.pth \
  --output runs/contourmpq-seed43
~~~

For a CUDA run, set up the PyTorch and Brevitas environment and prepare the MedSAM weights and Polyp data. The same guide shows how to score the saved masks and regenerate the tables and paired intervals. [Installation and reproduction](docs/reproduction.md)

## Polyp results

ContourMPQ improves over Global-MSE MPQ on the fixed **1,249-case holdout**, with **12 calibration draws** at AvgW3/A3. Positive values favor ContourMPQ.

| Paired effect | Mean | 95% confidence interval |
| --- | ---: | ---: |
| Dice gain (percentage points) | +2.04 | [1.00, 3.17] |
| Surface BF1 gain | +0.0227 | [0.0113, 0.0351] |
| Surface HD95 reduction (px) | 5.16 | [2.19, 8.47] |

These headline results use the fixed holdout shared across draws. The separate full-pool benchmark evaluates 1,960 non-calibration cases for each draw. [Reference results](reference/README.md) · [Split definitions](docs/data.md)

## Paper replay

Regenerate the Figure 4 and Figure 5 PDFs and the matched Polyp table fragments directly from the released results.

~~~bash
bash scripts/reproduce/paper.sh --output runs/paper
~~~

PDF rendering uses pdfLaTeX. [Paper artifact guide](paper/README.md) · [Run the matched evaluation](docs/reproduction.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [contourmpq/](contourmpq/) | Experiment commands, ISIC inputs, full-pool analysis, surface metrics and paired statistics |
| [pilot_dual/](pilot_dual/) | Matched quantization methods and bit allocation |
| [pilot_phase1/](pilot_phase1/) | Polyp data loader and legacy metrics |
| [segment_anything/](segment_anything/) | Adapted model code used by MedSAM |
| [manifests/](manifests/) | Locked calibration draws, development split, and fixed holdout |
| [reference/](reference/) | Polyp results, confidence intervals, and dataset-level draw effects |
| [paper/](paper/) | Paper overview, original PGFPlots templates, and replay guide |
| [scripts/reproduce/](scripts/reproduce/) | Paper replay |
| [tests/](tests/) | Metrics, paired statistics, provenance, CLI, paper replay, and quantization regressions |

## Citation and attribution

Kaibing Hu, Cenwei Zhang, and Lei You. *ContourMPQ: Boundary-Localized Output Probes for Mixed-Precision Quantization of MedSAM*. The public preprint link will be added here when available. [Citation metadata](CITATION.cff)

~~~bibtex
@unpublished{hu2026contourmpq,
  author = {Hu, Kaibing and Zhang, Cenwei and You, Lei},
  title  = {{ContourMPQ}: Boundary-Localized Output Probes for Mixed-Precision Quantization of {MedSAM}},
  year   = {2026},
  note   = {Preprint}
}
~~~

ContourMPQ's original code uses the Apache License 2.0. The bundled model code retains its upstream licenses and copyright notices. [Project license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
