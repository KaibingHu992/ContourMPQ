# ISIC 2018 inputs and splits for Table 3

ISIC and Polyp use the same [MedSAM dataset loader](../pilot_phase1/dataset.py) for calibration and evaluation. The [ISIC adapter](../contourmpq/isic.py) checks the original image and mask names and reconstructs the three calibration draws described in Appendix D. You can do this on a CPU without a MedSAM checkpoint.

## Prepare the two folders

Download the **2018 Task 1 training** input images and ground-truth masks from the [ISIC Challenge data page](https://challenge.isic-archive.com/data/). Follow the data provider's terms and citation guidance. The source papers are [Codella et al.](https://arxiv.org/abs/1902.03368) and [Tschandl et al.](https://doi.org/10.1038/sdata.2018.161).

Keep the original filenames. Under `data/ISIC2018/`, name the extracted image directory `images/` and the mask directory `masks/`. Each `ISIC_XXXXXXX.jpg` needs exactly one `ISIC_XXXXXXX_segmentation.png` with the same seven digits. On Linux you can link the extracted directories without copying files.

~~~bash
mkdir -p data/ISIC2018
ln -s "$PWD/ISIC2018_Task1-2_Training_Input" data/ISIC2018/images
ln -s "$PWD/ISIC2018_Task1_Training_GroundTruth" data/ISIC2018/masks
~~~

## Verify the three draws

From the repository root with Python 3.12, install the analysis dependencies and PyTorch. Skip the installation step if you have already set up the [CUDA environment](reproduction.md).

~~~bash
python -m pip install '.[analysis]' torch==2.7.1
python -m contourmpq prepare-isic --data-root data/ISIC2018 --output runs/isic-splits
~~~

The command expects 2,594 image-mask pairs. It uses a CPU PyTorch generator with seed 42 to permute the sorted images. The first 2,075 indices form the calibration pool. Each of seeds 43, 44 and 45 independently permutes this pool and selects its first 32 cases. Evaluation uses **all 2,562 other cases** in the original seed-42 order. The exclusion is specific to each draw.

The command checks the six canonical JSON hashes against values recorded by the original runs and writes `seed*_calibration.json` and `seed*_evaluation_all_noncal.json` to a new folder. These hashes cover filenames, split metadata and index order. They do not verify image bytes. Use a fresh output path for each run. Keep the generated manifests local.

## Read preprocessed samples

~~~python
from contourmpq.isic import load_draw

calibration, evaluation = load_draw("data/ISIC2018", seed=43)
assert (len(calibration), len(evaluation)) == (32, 2562)
sample = calibration[0]
print(sample["image"].shape, sample["mask_256"].shape, sample["bbox"].shape)
~~~

Both subsets use `PolypDataset(image_size=1024, bbox_shift=0)`. The loader resizes the RGB image to 1024 × 1024 with cubic interpolation and anti-aliasing, then applies per-image min–max normalization. It thresholds the original mask at values greater than 127, resizes it to 256 × 256 and 1024 × 1024 with nearest-neighbor interpolation, and takes the tight box of the larger mask with zero random shift. An empty mask uses the full image box.

## Run Table 3

Follow the [ISIC experiment commands](studies.md) for all five quantized methods, FP32 and aggregation. The `run --dataset isic` command rebuilds the verified manifests, runs inference and computes Band F1, Dice and surface HD95. Use `study isic` for the draw means. The separate `score` and `summarize` commands implement the matched Polyp holdout.
