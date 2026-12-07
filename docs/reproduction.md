# Reproduce the matched Polyp experiments

The commands run the AvgW3/A3 accuracy comparison on the three Polyp datasets, using the locked splits and the MedSAM ViT-B checkpoint. Run them from the repository root. The paper replay can render the released matched Polyp artifacts from aggregate CSVs. [Dataset layout and split definitions](data.md) · [Paper replay](../paper/README.md)

## Install the environment

Use Linux, Python 3.12, and a CUDA-capable NVIDIA GPU. The archived experiments used PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 12.8, plus Brevitas 0.12.0. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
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

Install the test dependency in the configured environment and run the regression suite from the repository root.

~~~bash
python -m pip install pytest==8.4.2
python -m pytest -q
~~~

The tests cover executable group probes on synthetic inputs, exact bit allocation, prediction cache round trips, and evaluation cohort selection. The archive results also provide a comparison for statistics computed from the original per-case scores. End-to-end evaluation needs the datasets, the checkpoint, and CUDA.

The source snapshot comes from the archived Inverse-slope Polyp runs for seeds 46–54 and includes the five matched quantized methods. The standalone version adds the command line interface, the surface scorer, and the summary script. The checksum file records the archived revision and the files in the release. [Source checksums](../source-checksums.json)
