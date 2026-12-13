# Reproduce the matched Polyp experiments

The commands run the AvgW3/A3 accuracy comparison on the three Polyp datasets, using the locked splits and the MedSAM ViT-B checkpoint. Run them from the repository root. The paper replay can render the released matched Polyp artifacts from aggregate CSVs. [Dataset layout and split definitions](data.md) · [Paper replay](../paper/README.md)

[Algorithm 1 in code](algorithm.md) maps the probes and bit solver to the paper. [Full-pool studies](studies.md) covers ISIC, the contextual baselines and the post-hoc band-radius comparison.

## Hardware and software used for the paper

The main comparison on the 1,249-case Polyp holdout used the same NVIDIA GeForce RTX 4090 system for ContourMPQ and Global-MSE. We replayed their frozen bit allocations on that system. The FP32 and Weighted-Boundary results also came from RTX 4090 replays.

| Component | Archived RTX 4090 environment |
| --- | --- |
| Hardware | 24 GiB of memory per GPU, two Intel Xeon Platinum 8352V CPUs, approximately 125 GiB of system RAM |
| System | Ubuntu 22.04.4 LTS, Linux 5.15.0-25-generic, NVIDIA driver 535.274.02 |
| Runtime | Python 3.8.20, PyTorch 2.4.1+cu121, torchvision 0.19.1, CUDA 12.1, cuDNN 9.1 |
| Model and quantization | Brevitas 0.12.0, timm 0.5.4 |
| Analysis and imaging | NumPy 1.24.4, SciPy 1.8.1, scikit-image 0.19.3, Pillow 9.2.0 |

Uniform W3/A3 uses a fixed set of archived predictions. Inverse-slope combines archived predictions for seeds 43–45 with RTX 5090 runs for seeds 46–54 (PyTorch 2.7.1, torchvision 0.22.1, CUDA 12.8). See the `source` column in [Table 2](../reference/table-2-polyp-holdout1249.csv) and `reference_source` in the [paired effects](../reference/paired-holdout-effects.csv). Pairing cases and calibration draws does not control for hardware differences. The paper reports the B200 evaluations and timing measurements separately.

## Install the public release

Use Python 3.12 for the public package. Its pinned dependencies differ from the archived RTX 4090 environment above. Install `'.[analysis]'` for mask scoring and bootstrapping.

For matched quantization, use Linux and a CUDA-capable NVIDIA GPU. Install the CUDA wheels before the evaluation extra so pip reuses the CUDA builds. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install '.[cuda]'
~~~

## Run one method and calibration draw

Select the CUDA index visible to the Python process. The example runs ContourMPQ with 32 calibration images from seed 43.

~~~bash
python -m contourmpq run \
  --method contourmpq --seed 43 --device cuda:0 \
  --data-root data --checkpoint checkpoints/medsam_vit_b.pth \
  --output runs/contourmpq-seed43
~~~

Use seeds 43–54 for `contourmpq`, `global-mse`, `inverse-slope`, and `weighted-boundary`. Use a seed-43 `uniform` run for the fixed Uniform W3/A3 and FP32 references. Each invocation runs one configuration and saves `results/results.json` and packed binary predictions to its own output directory.

The four MPQ variants share candidate weight bits 2–8, fixed A3, the monotone cost envelope, and an exact parameter-weighted AvgW3 budget. They quantify the effect of one attention or MLP group at a time with the same Brevitas operators used for the final allocation. MedSAM uses deterministic ground-truth box prompts for calibration and evaluation. The ContourMPQ score uses the FP32 predicted mask to define the band.

## Score the saved masks

Compute the seven surface and region metrics on the fixed holdout. The score command reads the saved masks on CPU.

~~~bash
python -m contourmpq score \
  --run-dir runs/contourmpq-seed43 --data-root data \
  --output scores/contourmpq-seed43.csv
~~~

Name each MPQ score file `<method>-seed<seed>.csv`. Score the Uniform run as `uniform.csv`, then score its FP32 predictions as `fp32.csv` using `--fp32`. The `--cohort full1960` option scores the 1,960 non-calibration cases for the selected draw.

Surface BF1 matches one-pixel mask surfaces within a two-pixel Euclidean tolerance on the 1,024 × 1,024 evaluation grid. The legacy `boundary_f1` field in the runner's JSON measures Band F1. Use `bf1_surface2` from the scorer for the holdout comparison.

## Rebuild the holdout tables and intervals

~~~bash
python -m contourmpq summarize --scores-dir scores --output recomputed
~~~

The summary uses the 1,249-case CSVs for the four MPQ variants across 12 draws and the two fixed references. Means weight the three datasets equally. The paired 95% intervals use 20,000 bootstrap resamples of draws and cases within datasets, with the same sampled draws and cases shared across methods. The published number formats differ across artifacts. [Reference CSVs and figure mapping](../reference/README.md)

Use the generated statistics to render the figures and prepare the LaTeX tables.

~~~bash
bash scripts/reproduce/paper.sh --stats-dir recomputed --output runs/paper-from-scores
~~~

## Tests and source checksums

Run the unit tests from the repository root.

~~~bash
python -m pip install '.[dev]'
python -m pytest -q
~~~

After editing release files, refresh the SHA-256 manifest from Git and commit it with those changes. [Source checksums](../source-checksums.json)

~~~bash
python -m contourmpq.provenance --refresh
python -m contourmpq.provenance --check
~~~
