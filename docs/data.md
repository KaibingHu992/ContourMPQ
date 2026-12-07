# Datasets and checkpoint

Download the MedSAM ViT-B checkpoint to `checkpoints/medsam_vit_b.pth`. The launcher checks that its SHA-256 matches the checkpoint used for the paper. [MedSAM ViT-B weights](https://zenodo.org/records/10689643)

| Directory under `data/` | Images | Input files |
| --- | ---: | --- |
| Kvasir-SEG | 1,000 | Original Kvasir-SEG JPG files. [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) |
| CVC-ColonDB | 380 | `1.png` through `380.png`. [PraNet test data](https://github.com/DengPingFan/PraNet#2-data-preparation) |
| CVC-ClinicDB | 612 | `1.png` through `612.png`. [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/) |

Give each dataset `images/` and `masks/` subdirectories. Each image and mask pair needs the same filename stem. For a CVC-ClinicDB release in TIFF format, convert the files losslessly to PNG and retain the numeric stems. The launcher verifies the ordered case identities against the manifests.

## Evaluation cohorts

The Polyp pool has 1,992 cases. Each calibration draw uses 32 images, with 11 from Kvasir, 11 from ColonDB, and 10 from ClinicDB. The larger evaluation pool contains the 1,960 cases outside the current calibration draw.

The fixed holdout excludes the 398 development cases and the union of 345 cases used across the 12 calibration draws. It contains 677 Kvasir cases, 192 ColonDB cases, and 380 ClinicDB cases. The paired holdout uses the same cases in every draw. [Fixed holdout](../manifests/holdout1249.json) · [Locked development and calibration manifests](../manifests/locked/)
