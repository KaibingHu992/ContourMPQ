# Reproduce the matched Polyp experiments

The commands run the AvgW3/A3 accuracy comparison on the three Polyp datasets, using the locked splits and the MedSAM ViT-B checkpoint. Run them from the repository root. The paper replay can render the released matched Polyp artifacts from aggregate CSVs. [Dataset layout and split definitions](data.md) · [Paper replay](../paper/README.md)

## Install the environment

Use Python 3.12 for the released dependencies. Install `.` for paper replay, `'.[analysis]'` for CPU mask scoring and bootstrapping, or `'.[dev]'` for CPU verification. These installs do not pull in PyTorch.

For matched quantization, use Linux and a CUDA-capable NVIDIA GPU. The archived experiments used PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 12.8, plus Brevitas 0.12.0. Install the CUDA wheels before the evaluation extra so pip reuses the CUDA builds. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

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

## Verify the code

Run the CPU verification suite from the repository root. The verifier checks release provenance, runs Ruff and pytest, and regenerates the TeX and plot inputs. It needs neither pdfLaTeX nor the datasets and checkpoint.

~~~bash
python -m pip install '.[dev]'
bash scripts/reproduce/verify.sh
~~~

The CPU tests cover mask metric edge cases, paired resampling, invalid score CSVs, source provenance, dry-run commands, and the released paper replay. With the evaluation dependencies installed, the suite also exercises legacy group probes, exact allocation, prediction caching, and cohort selection on synthetic inputs.

The checksum manifest records the archived source revision and the SHA-256 of every released file except the manifest itself. In Git, verification checks the complete release inventory and flags unlisted, changed, or missing files. From an extracted source archive it checks the files listed in the manifest. After editing release files, refresh the manifest from Git and commit it with those changes. [Source checksums](../source-checksums.json)

~~~bash
python -m contourmpq.provenance --refresh
python -m contourmpq.provenance --check
~~~
