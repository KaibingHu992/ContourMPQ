# Datasets and checkpoint

For the transfer experiment in Table 3, see [ISIC 2018 inputs and splits](isic.md).

## Polyp datasets

Download the MedSAM ViT-B checkpoint to `checkpoints/medsam_vit_b.pth`. The launcher checks that its SHA-256 matches the checkpoint used for the paper. [MedSAM ViT-B weights](https://zenodo.org/records/10689643)

| Directory under `data/` | Images | Input files |
| --- | ---: | --- |
| Kvasir-SEG | 1,000 | Original Kvasir-SEG JPG files. [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) |
| CVC-ColonDB | 380 | `1.png` through `380.png`. [PraNet test data](https://github.com/DengPingFan/PraNet#2-data-preparation) |
| CVC-ClinicDB | 612 | `1.png` through `612.png`. [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/) |

Give each dataset `images/` and `masks/` subdirectories. Each image and mask pair needs the same filename stem. The launcher verifies the ordered case identities against the manifests. For calibration and evaluation the [shared loader](../pilot_phase1/dataset.py) uses the [same pixel, mask and box transforms as ISIC](isic.md#read-preprocessed-samples).

### Optional CVC-ClinicDB TIFF conversion

Skip this step if you already have the numbered PNG files. For a TIFF release, point the two source paths below at the extracted image and mask directories. This example requires the analysis dependencies. It preserves the numeric stems and checks pixel equality after writing each PNG into a new directory.

~~~python
from pathlib import Path

import numpy as np
from PIL import Image

sources = {"images": Path("Original"), "masks": Path("Ground Truth")}
target = Path("data/CVC-ClinicDB")
for kind, folder in sources.items():
    files = [p for p in folder.iterdir() if p.suffix.lower() in {".tif", ".tiff"}]
    if len(files) != 612 or {p.stem for p in files} != {str(i) for i in range(1, 613)}:
        raise ValueError(f"Expected one TIFF per case in {folder}")
    (target / kind).mkdir(parents=True, exist_ok=False)
    for path in files:
        output = target / kind / (path.stem + ".png")
        with Image.open(path) as original:
            original.save(output)
            with Image.open(output) as saved:
                np.testing.assert_array_equal(np.asarray(original), np.asarray(saved))
~~~

## Evaluation cohorts

The Polyp pool has 1,992 cases. Each calibration draw uses 32 images, with 11 from Kvasir, 11 from ColonDB, and 10 from ClinicDB. The larger evaluation pool contains the 1,960 cases outside the current calibration draw.

The fixed holdout excludes the 398 development cases and the union of 345 cases used across the 12 calibration draws. It contains 677 Kvasir cases, 192 ColonDB cases, and 380 ClinicDB cases. The paired holdout uses the same cases in every draw. [Fixed holdout](../manifests/holdout1249.json) · [Locked development and calibration manifests](../manifests/locked/)
