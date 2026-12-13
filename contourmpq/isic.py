"""ISIC 2018 Task 1 inputs for Table 3 and Appendix D.

Only the filename convention and cohort selection are ISIC-specific. The
shared MedSAM loader handles pixels, masks and prompts for both datasets.
"""

import hashlib
import json
import re
from pathlib import Path


SEEDS = (43, 44, 45)
SPLIT_SEED = 42
CASES = 2594
CALIBRATION = 32

# Canonical manifest digests recorded by the ISIC runs, in calibration and
# evaluation order. The hashes bind the original filenames and index order.
EXPECTED = {
    43: (
        "51b75bd18bdc062942a5d416c33dfdc7b2fd617340b1a4f8ce2dce4fcc917b4a",
        "65830c819cb9db15b0995cf51329351070f33774489d78053c4766bb2d2bbb31",
    ),
    44: (
        "faf03bb44bcdff078c7aa4165829a9b410fa3dbfb993ac770eb19ba0fe99f12a",
        "3d5c9110a01ba276997ee6fc63b2fb7e9c1fe13469f5f05b4d702662d896723a",
    ),
    45: (
        "3b64a527b4ebec3d8317d9ddf31a72fec7477499ccada21fbd85f993ead2363a",
        "dc90532f31acdbe0c0eda9e0bc3c06ee4377d407292caeecc36597119f77507f",
    ),
}


def check_pairs(images, masks):
    """Check the actual lists the loader will zip, including their order."""
    if len(images) != len(masks) or len(set(images)) != len(images):
        raise ValueError("Expected one distinct ISIC image per mask.")
    for image, mask in zip(images, masks):
        if not re.fullmatch(r"ISIC_[0-9]{7}\.jpg", image):
            raise ValueError(f"Unexpected ISIC training image name: {image}")
        if mask != f"{Path(image).stem}_segmentation.png":
            raise ValueError(f"ISIC mask does not match {image}: {mask}")


def open_dataset(data_root):
    """Load the unmodified training folders with the same settings as Polyp."""
    try:
        from pilot_phase1.dataset import PolypDataset
    except ImportError as exc:
        raise ValueError("Install the analysis dependencies and PyTorch for ISIC.") from exc

    try:
        dataset = PolypDataset(data_root, image_size=1024, bbox_shift=0)
    except AssertionError as exc:
        raise ValueError(f"Invalid ISIC input folders: {exc}") from exc
    check_pairs(dataset.img_files, dataset.mask_files)
    if len(dataset) != CASES:
        raise ValueError(f"Expected {CASES} ISIC training pairs, found {len(dataset)}.")
    return dataset


def _draw(seed):
    """Sample Cal32 from the original 80% pool and evaluate its full complement."""
    import torch

    def permutation(size, rng_seed):
        generator = torch.Generator(device="cpu").manual_seed(rng_seed)
        return torch.randperm(size, generator=generator, device="cpu").tolist()

    order = permutation(CASES, SPLIT_SEED)
    pool = order[:round(0.8 * CASES)]
    calibration = [pool[i] for i in permutation(len(pool), seed)[:CALIBRATION]]
    excluded = set(calibration)
    return calibration, [index for index in order if index not in excluded]


def _manifest(images, indices, seed, kind):
    entries = [
        {
            "dataset": "ISIC2018",
            "dataset_index": 0,
            "source_index": index,
            "case_id": images[index],
            "image_path": f"images/{images[index]}",
            "order_index": position,
        }
        for position, index in enumerate(indices)
    ]
    payload = {
        "schema": "w3_publish_isic_locked_manifest_v1",
        "kind": kind,
        "split_seed": SPLIT_SEED,
        "calibration_seed": seed,
        "dataset": "ISIC2018",
        "domain_counts": {"ISIC2018": len(entries)},
        "case_count": len(entries),
        "entries": entries,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def verified_draw(images, seed):
    """Reject a different cohort or permutation before emitting any split."""
    if seed not in SEEDS:
        raise ValueError(f"ISIC calibration seed must be one of {SEEDS}.")
    calibration, evaluation = _draw(seed)
    pair = (
        _manifest(images, calibration, seed, "calibration32"),
        _manifest(images, evaluation, seed, "evaluation_all_noncal2562"),
    )
    if tuple(item["manifest_sha256"] for item in pair) != EXPECTED[seed]:
        raise ValueError(f"ISIC seed {seed} does not match the archived filenames and split.")
    return pair


def verify_runtime(args):
    """Table 3 and Appendix D. Bind the runner to the archived ISIC Cal32 draw."""
    if (
        len(args.data_roots) != 1 or args.split_seed != SPLIT_SEED
        or args.cal_sizes != [CALIBRATION] or args.calibration_order != "balanced"
        or args.cal_bs != 1 or args.eval_bs != 1
        or args.eval_scope != "all_non_calibration"
        or args.eval_exclude_calibration_sizes != [CALIBRATION]
    ):
        raise ValueError("Expected ISIC Cal32 with all 2,562 non-calibration cases.")
    dataset = open_dataset(args.data_roots[0])
    seed = args.calibration_seed
    pair = verified_draw(dataset.img_files, seed)
    result = {"verified": True, "calibration_evaluation_overlap_count": 0}
    for key, name, expected in zip(
        ("calibration", "evaluation"), ("calibration", "evaluation_all_noncal"), pair
    ):
        path = Path(args.locked_manifest_dir) / f"seed{seed}_{name}.json"
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"ISIC manifest differs from the runtime split: {path.name}")
        result[f"{key}_manifest"] = path.name
        result[f"{key}_manifest_sha256"] = expected["manifest_sha256"]
        result[f"{key}_domain_counts"] = expected["domain_counts"]
        result[f"{key}_case_count"] = expected["case_count"]
    return result


def load_draw(data_root, seed):
    """Return ordered calibration and evaluation subsets, with lazy preprocessing."""
    dataset = open_dataset(data_root)
    from torch.utils.data import Subset

    return tuple(
        Subset(dataset, [row["source_index"] for row in manifest["entries"]])
        for manifest in verified_draw(dataset.img_files, seed)
    )


def prepare(data_root, output):
    """Write only relative metadata. Do not copy images or overwrite a prior run."""
    dataset = open_dataset(data_root)
    documents = {}
    for seed in SEEDS:
        calibration, evaluation = verified_draw(dataset.img_files, seed)
        documents[f"seed{seed}_calibration.json"] = calibration
        documents[f"seed{seed}_evaluation_all_noncal.json"] = evaluation

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, manifest in documents.items():
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    return {name: doc["manifest_sha256"] for name, doc in documents.items()}
