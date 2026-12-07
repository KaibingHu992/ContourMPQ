# ContourMPQ

**Boundary-Localized Output Probes for Mixed-Precision Quantization of MedSAM**  
Kaibing Hu, Cenwei Zhang, and Lei You

This repository contains the implementation for the matched AvgW3/A3 Polyp experiments in the ContourMPQ preprint. It provides the four mixed-precision methods, the uniform W3/A3 baseline, the MedSAM FP32 reference evaluation, and the score aggregation for Tables 2–3, Figures 4–5, and the corresponding appendix intervals. The license for the ContourMPQ code is pending author confirmation. Third-party notices are included separately. [Third-party notices](THIRD_PARTY_NOTICES.md)

## Environment

Use Linux, Python 3.12, and a CUDA-capable NVIDIA GPU. The archived experiment used the PyTorch 2.7.1 and torchvision 0.22.1 CUDA 12.8 builds with Brevitas 0.12.0. Run the commands from this repository's root. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
~~~

## Inputs and cohort

Obtain the MedSAM ViT-B checkpoint and the three Polyp datasets from their providers. Place the checkpoint under `checkpoints/medsam_vit_b.pth`. The launcher verifies the paper's checkpoint SHA-256. [MedSAM ViT-B weights](https://zenodo.org/records/10689643)

| Directory under `data/` | Images | Data source |
| --- | ---: | --- |
| Kvasir-SEG | 1,000 | [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) |
| CVC-ColonDB | 380 | The CVC-ColonDB folder in [PraNet's test data](https://github.com/DengPingFan/PraNet#2-data-preparation) |
| CVC-ClinicDB | 612 | The full [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/) |

Each dataset root needs `images/` and `masks/` subdirectories. Match each mask's filename stem to its image. Preserve the original Kvasir-SEG JPG filenames and use `1.png` through `380.png` for CVC-ColonDB and `1.png` through `612.png` for CVC-ClinicDB. If the CVC-ClinicDB download contains TIFF files, convert images and masks losslessly to PNG while keeping the numeric stems. The launcher checks the order and identities against the locked case lists before starting.

The complete pool contains 1,992 cases. Each Cal32 draw uses 32 images (11 Kvasir, 11 ColonDB, and 10 ClinicDB), leaving 1,960 non-calibration cases for that draw. The fixed holdout excludes the 398 development cases and the union of 345 images used by any of the 12 calibration draws, leaving 677 Kvasir, 192 ColonDB, and 380 ClinicDB cases. [Fixed holdout manifest](manifests/holdout1249.json)

## Matched evaluation

Launch a single method and draw by choosing a visible CUDA device. This example runs ContourMPQ on seed 43. Add `--dry-run` to inspect the underlying command.

~~~bash
python -m contourmpq run \
  --method contourmpq --seed 43 --device cuda:0 \
  --data-root data --checkpoint checkpoints/medsam_vit_b.pth \
  --output runs/contourmpq-seed43
~~~

Repeat with seeds 43–54 and methods `contourmpq`, `global-mse`, `inverse-slope`, and `weighted-boundary`. The uniform method also writes the FP32 evaluation. Use one seed-43 Uniform run for the two fixed holdout references. The mixed-precision methods share the exact parameter-weighted AvgW3 budget, fixed A3, probe allocator, candidate grid, and calibration inputs. The four variants differ in the score used for the group-bit actions. The accuracy evaluation uses Brevitas quantization and deterministic boxes from the ground-truth masks.

Each run produces `results/results.json` and cached binary predictions under its output directory. The Polyp surface scorer reads the saved predictions and computes the paper's seven metrics on the fixed holdout. Surface BF1 matches mask-surface pixels at 2 px on the 1,024 × 1,024 grid. The legacy `boundary_f1` field in results.json measures Band F1.

~~~bash
python -m contourmpq score \
  --run-dir runs/contourmpq-seed43 --data-root data \
  --output scores/contourmpq-seed43.csv
~~~

Use the same method/seed convention for the other score files. Score the Uniform run as `scores/uniform.csv` and score its FP32 predictions using `--fp32` and `--output scores/fp32.csv`. To score a draw's larger evaluation pool, set `--cohort full1960`.

~~~bash
python -m contourmpq summarize --scores-dir scores --output recomputed
~~~

The summary uses equal dataset weight and 20,000 paired resamples of calibration draws and cases. It matches methods by dataset, case, and draw and treats Uniform and FP32 as fixed references. The reference directory contains the holdout aggregates from the preprint. [Reported results](reference/)

## Source provenance

The source snapshot comes from the archived Inverse-slope Polyp runs for seeds 46–54. It contains the implementations of all five matched quantized methods. The packaged changes make data paths configurable, preserve source provenance when running from an extracted ZIP, and name the Uniform and FP32 prediction caches. The release checksum file records the archived source revision and the packaged files. [Source checksums](source-checksums.json)
