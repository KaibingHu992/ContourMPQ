<div align="center">

# ContourMPQ

**Boundary-Localized Output Probes for Mixed-Precision Quantization of MedSAM**

Kaibing Hu · Cenwei Zhang · Lei You

[Method](#method) · [Quick start](#quick-start) · [Polyp results](#polyp-results) · [Paper replay](paper/README.md) · [Reproduction guide](docs/reproduction.md)

</div>

## Method

ContourMPQ allocates weight bits across the attention and MLP groups of MedSAM ViT-B. It measures how each candidate quantization action changes the decoder logits near the FP32 mask boundary. It then uses these costs to select an exact parameter-weighted average bit budget.

~~~mermaid
flowchart LR
    A["FP32 MedSAM logits"] --> B["Radius-2 pseudo-boundary band"]
    C["Probe one encoder group and candidate weight bit<br/>Fixed A3 activations"] --> D["Mean squared logit error in the band"]
    B --> D
    D --> E["Monotone cost envelope"]
    E --> F["Exact AvgW3 assignment<br/>Dynamic programming"]
~~~

The matched AvgW3/A3 study holds the quantizer and calibration data fixed while comparing boundary-localized, global MSE, inverse-slope, and soft boundary-weighted scores. Uniform W3/A3 and FP32 MedSAM provide fixed references.

## Quick start

Clone the repository and use Python 3.12 to inspect the command for a single Cal32 draw. The dry run only prints the parameters.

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

The aggregate CSVs cover Tables 2–3 (Polyp), Figures 4–5, and the appendix intervals. [Reference results](reference/README.md)

## Paper replay

Regenerate the Figure 4 and Figure 5 PDFs and the matched Polyp table fragments directly from the released results.

~~~bash
bash scripts/reproduce/paper.sh --output runs/paper
~~~

This replay uses Python and pdfLaTeX. The CUDA evaluation and the case-level scoring steps have their own entry points. [Paper artifact guide](paper/README.md) · [Run the matched evaluation](docs/reproduction.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [contourmpq/](contourmpq/) | Command line interface, surface metrics, and paired statistics |
| [pilot_dual/](pilot_dual/) | Matched quantization methods and bit allocation |
| [pilot_phase1/](pilot_phase1/) | Polyp data loader and legacy metrics |
| [segment_anything/](segment_anything/) | Adapted model code used by MedSAM |
| [manifests/](manifests/) | Locked calibration draws, development split, and fixed holdout |
| [reference/](reference/) | Polyp results, confidence intervals, and dataset-level draw effects |
| [paper/](paper/) | Original PGFPlots templates, strip positions, and replay guide |
| [scripts/reproduce/](scripts/reproduce/) | Paper replay entry point |
| [tests/](tests/) | Quantization probe and evaluation regression tests |

## Citation and attribution

Kaibing Hu, Cenwei Zhang, and Lei You. *ContourMPQ: Boundary-Localized Output Probes for Mixed-Precision Quantization of MedSAM*. [Citation metadata](CITATION.cff)

The bundled model code retains its upstream notices and licenses. [Third-party notices](THIRD_PARTY_NOTICES.md)
