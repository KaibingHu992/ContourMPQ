"""Dataset identities and fixed experimental inputs for the paper."""

import json
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKSUM_NAME = "source-checksums.json"


def asset_root():
    if (ROOT / CHECKSUM_NAME).is_file() or (ROOT / ".git").exists():
        return ROOT
    try:
        distribution = metadata.distribution("contourmpq")
    except metadata.PackageNotFoundError:
        return ROOT
    for entry in distribution.files or ():
        if entry.name == CHECKSUM_NAME:
            return entry.locate().resolve().parent
    return ROOT


ASSET_ROOT = asset_root()
LOCKED = ASSET_ROOT / "manifests" / "locked"
DOMAINS = ("Kvasir", "ColonDB", "ClinicDB")
FOLDERS = ("Kvasir-SEG", "CVC-ColonDB", "CVC-ClinicDB")
SEEDS = tuple(range(43, 55))
METRICS = ("dice", "iou", "bf1_surface2", "surface_hd95", "assd", "nsd_3", "boundary_iou_3")
CHECKPOINT_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
PUBLICATION_COHORT = "holdout1249"
METHODS = ("contourmpq", "global-mse", "inverse-slope", "weighted-boundary", "uniform")


LABELS = {
    "fp32": "FP32 MedSAM",
    "uniform": "Uniform W3/A3",
    "global-mse": "Global-MSE MPQ",
    "inverse-slope": "Inverse-slope MPQ",
    "weighted-boundary": "Weighted-Boundary MPQ",
    "contourmpq": "ContourMPQ",
}
FIXED = ("fp32", "uniform")
COMPARATORS = ("uniform", "global-mse", "inverse-slope", "weighted-boundary")
EFFECTS = (
    "dice_gain_pp", "iou_gain", "bf1_gain", "surface_hd95_reduction_px",
    "assd_reduction_px", "nsd3_gain", "boundary_iou3_gain",
)
PLOT_METRICS = (0, 2, 3)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data_roots(data_root):
    return tuple(data_root / name for name in FOLDERS)


def case_key(entry):
    return entry["dataset"], entry["case_id"]


def calibration_entries(seed):
    return read_json(LOCKED / f"seed{seed}_calibration.json")["entries"]


def cohort_entries(cohort=PUBLICATION_COHORT, seed=43):
    holdout = read_json(ASSET_ROOT / "manifests" / "holdout1249.json")["entries"]
    if cohort == PUBLICATION_COHORT:
        return holdout
    development = read_json(LOCKED / "evaluation_398.json")["entries"]
    calibration = {
        case_key(entry): entry
        for draw_seed in SEEDS
        for entry in calibration_entries(draw_seed)
    }
    if cohort == "population":
        extra = [*development, *calibration.values()]
    elif cohort == "full1960":
        excluded = {case_key(entry) for entry in calibration_entries(seed)}
        extra = [*development, *(row for key, row in calibration.items() if key not in excluded)]
    else:
        raise ValueError(f"Unknown cohort: {cohort}")
    return sorted([*holdout, *extra], key=lambda row: (row["dataset_index"], row["source_index"]))
