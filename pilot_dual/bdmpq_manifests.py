"""Build and verify the locked BD-MPQ calibration, diagnostic, and eval manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import torch

from pilot_phase1.dataset import PolypDataset


PLAN_SHA256 = "5ab9c2fd0933e8670a6bd0748d9ce4036a3de04c40edc9f5c633bfe25dc5d589"
DATASET_NAMES = ("Kvasir", "ColonDB", "ClinicDB")
CAL_SOURCE_SIZES = (64, 38, 26)
BALANCED_COUNTS = (11, 11, 10)
CALIBRATION_SEEDS = (43, 44, 45)


def _canonical_sha256(payload):
    body = dict(payload)
    body.pop("manifest_sha256", None)
    encoded = json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _split_indices(length, split_seed=42):
    generator = torch.Generator().manual_seed(int(split_seed))
    order = torch.randperm(int(length), generator=generator).tolist()
    n_train = max(1, int(round(int(length) * 0.8)))
    return order[:n_train], order[n_train:]


def _select_indices(indices, count, seed, dataset_index):
    indices = list(indices)
    generator = torch.Generator().manual_seed(
        int(seed) + 1009 * int(dataset_index)
    )
    order = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[position] for position in order[: int(count)]]


def _entry(dataset, dataset_root, dataset_index, source_index):
    case_id = dataset.img_files[int(source_index)]
    return {
        "dataset": str(dataset_index[0]),
        "dataset_index": int(dataset_index[1]),
        "source_index": int(source_index),
        "case_id": case_id,
        "image_path": os.path.join("images", case_id).replace("\\", "/"),
    }


def _round_robin(per_domain):
    rows = []
    max_length = max((len(entries) for entries in per_domain), default=0)
    for offset in range(max_length):
        for entries in per_domain:
            if offset < len(entries):
                rows.append(dict(entries[offset]))
    for order_index, row in enumerate(rows):
        row["order_index"] = int(order_index)
    return rows


def _manifest(kind, entries, split_seed, calibration_seed, selection, assertions):
    counts = {name: 0 for name in DATASET_NAMES}
    for entry in entries:
        counts[entry["dataset"]] += 1
    payload = {
        "schema": "bdmpq_locked_manifest_v1",
        "plan_sha256": PLAN_SHA256,
        "kind": kind,
        "split_seed": int(split_seed),
        "calibration_seed": (
            None if calibration_seed is None else int(calibration_seed)
        ),
        "domain_counts": counts,
        "case_count": int(len(entries)),
        "selection": selection,
        "assertions": assertions,
        "entries": entries,
    }
    payload["manifest_sha256"] = _canonical_sha256(payload)
    return payload


def verify_manifest(payload):
    expected = _canonical_sha256(payload)
    if payload.get("manifest_sha256") != expected:
        raise RuntimeError("Manifest SHA256 verification failed")
    entries = payload.get("entries", [])
    identities = [
        (entry["dataset"], int(entry["source_index"])) for entry in entries
    ]
    if len(identities) != len(set(identities)):
        raise RuntimeError("Manifest contains duplicate dataset/source_index pairs")
    if [entry["order_index"] for entry in entries] != list(range(len(entries))):
        raise RuntimeError("Manifest order_index is not contiguous and deterministic")
    observed_counts = {name: 0 for name in DATASET_NAMES}
    for entry in entries:
        observed_counts[entry["dataset"]] += 1
    if observed_counts != payload.get("domain_counts"):
        raise RuntimeError("Manifest domain counts do not match entries")
    return expected


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    verify_manifest(payload)
    return payload


def build_locked_manifests(
    data_roots,
    output_dir,
    split_seed=42,
    calibration_seeds=CALIBRATION_SEEDS,
    return_payloads=False,
):
    if len(data_roots) != len(DATASET_NAMES):
        raise ValueError("Exactly three Polyp data roots are required")
    datasets = [
        PolypDataset(root, bbox_shift=0, image_size=1024) for root in data_roots
    ]
    train_indices = []
    evaluation_indices = []
    for dataset in datasets:
        train, evaluation = _split_indices(len(dataset), split_seed=split_seed)
        train_indices.append(train)
        evaluation_indices.append(evaluation)

    evaluation_entries = []
    for dataset_index, (root, dataset, indices) in enumerate(
        zip(data_roots, datasets, evaluation_indices)
    ):
        name = DATASET_NAMES[dataset_index]
        evaluation_entries.extend(
            _entry(dataset, root, (name, dataset_index), index) for index in indices
        )
    for order_index, row in enumerate(evaluation_entries):
        row["order_index"] = int(order_index)
    evaluation_identities = {
        (entry["dataset"], entry["source_index"])
        for entry in evaluation_entries
    }
    evaluation_manifest = _manifest(
        "evaluation_398",
        evaluation_entries,
        split_seed,
        None,
        {
            "rule": "torch_randperm_split42_last_20_percent",
            "dataset_order": list(DATASET_NAMES),
            "bbox_shift": 0,
            "eval_batch_size": 1,
        },
        {
            "expected_case_count": 398,
            "case_count_matches": len(evaluation_entries) == 398,
        },
    )
    if not evaluation_manifest["assertions"]["case_count_matches"]:
        raise RuntimeError(
            f"Expected 398 held-out cases, got {len(evaluation_entries)}"
        )

    manifests = {"evaluation_398.json": evaluation_manifest}
    for calibration_seed in calibration_seeds:
        calibration_per_domain = []
        diagnostic_per_domain = []
        calibration_identities = set()
        diagnostic_identities = set()
        for dataset_index, (root, dataset, train) in enumerate(
            zip(data_roots, datasets, train_indices)
        ):
            name = DATASET_NAMES[dataset_index]
            calibration_source = _select_indices(
                train,
                CAL_SOURCE_SIZES[dataset_index],
                calibration_seed,
                dataset_index,
            )
            probe_indices = calibration_source[: BALANCED_COUNTS[dataset_index]]
            calibration_rows = [
                _entry(dataset, root, (name, dataset_index), index)
                for index in probe_indices
            ]
            calibration_per_domain.append(calibration_rows)
            calibration_identities.update(
                (row["dataset"], row["source_index"])
                for row in calibration_rows
            )

            remaining = [index for index in train if index not in set(probe_indices)]
            diagnostic_indices = _select_indices(
                remaining,
                BALANCED_COUNTS[dataset_index],
                int(calibration_seed) + 500000,
                dataset_index,
            )
            diagnostic_rows = [
                _entry(dataset, root, (name, dataset_index), index)
                for index in diagnostic_indices
            ]
            diagnostic_per_domain.append(diagnostic_rows)
            diagnostic_identities.update(
                (row["dataset"], row["source_index"])
                for row in diagnostic_rows
            )

        calibration_entries = _round_robin(calibration_per_domain)
        diagnostic_entries = _round_robin(diagnostic_per_domain)
        calibration_overlap = calibration_identities & evaluation_identities
        diagnostic_calibration_overlap = (
            diagnostic_identities & calibration_identities
        )
        diagnostic_evaluation_overlap = diagnostic_identities & evaluation_identities
        if calibration_overlap:
            raise RuntimeError("Calibration manifest overlaps held-out evaluation")
        if diagnostic_calibration_overlap or diagnostic_evaluation_overlap:
            raise RuntimeError("Diagnostic manifest overlaps calibration/evaluation")

        calibration_manifest = _manifest(
            "calibration32",
            calibration_entries,
            split_seed,
            calibration_seed,
            {
                "rule": "seeded_calibration_source_then_balanced_round_robin_prefix",
                "calibration_source_sizes": dict(zip(DATASET_NAMES, CAL_SOURCE_SIZES)),
                "probe_domain_counts": dict(zip(DATASET_NAMES, BALANCED_COUNTS)),
                "bbox_shift": 0,
            },
            {
                "heldout_overlap_count": 0,
                "heldout_overlap_verified": True,
            },
        )
        diagnostic_manifest = _manifest(
            "diagnostic32",
            diagnostic_entries,
            split_seed,
            calibration_seed,
            {
                "rule": "train_only_seed_plus_500000_balanced_round_robin",
                "diagnostic_seed": int(calibration_seed) + 500000,
                "domain_counts": dict(zip(DATASET_NAMES, BALANCED_COUNTS)),
                "bbox_shift": 0,
            },
            {
                "calibration_overlap_count": 0,
                "evaluation_overlap_count": 0,
                "overlap_verified": True,
            },
        )
        manifests[f"seed{calibration_seed}_calibration.json"] = calibration_manifest
        manifests[f"seed{calibration_seed}_diagnostic.json"] = diagnostic_manifest

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        for filename, payload in manifests.items():
            verify_manifest(payload)
            path = os.path.join(output_dir, filename)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
    if return_payloads:
        return manifests
    return {
        filename: payload["manifest_sha256"]
        for filename, payload in manifests.items()
    }


def verify_paper_draw(args):
    """Algorithm 1 inputs and Appendix D. Check the split before probing."""
    if args.dataset_names == ["ISIC2018"]:
        from contourmpq.isic import verify_runtime
        return verify_runtime(args)
    return verify_locked_runtime(
        args.data_roots, args.dataset_names, args.split_seed,
        args.calibration_seed, args.locked_manifest_dir,
    )


def verify_locked_runtime(
    data_roots,
    dataset_names,
    split_seed,
    calibration_seed,
    manifest_dir,
):
    if list(dataset_names) != list(DATASET_NAMES):
        raise RuntimeError(
            f"Locked manifest dataset order must be {list(DATASET_NAMES)}"
        )
    expected = build_locked_manifests(
        data_roots,
        output_dir=None,
        split_seed=split_seed,
        calibration_seeds=[calibration_seed],
        return_payloads=True,
    )
    filenames = [
        "evaluation_398.json",
        f"seed{int(calibration_seed)}_calibration.json",
        f"seed{int(calibration_seed)}_diagnostic.json",
    ]
    loaded = {}
    for filename in filenames:
        path = os.path.join(manifest_dir, filename)
        payload = load_manifest(path)
        if payload != expected[filename]:
            raise RuntimeError(f"Locked manifest does not match runtime split: {path}")
        loaded[filename] = payload
    calibration = loaded[f"seed{int(calibration_seed)}_calibration.json"]
    evaluation = loaded["evaluation_398.json"]
    return {
        "manifest_dir": os.path.abspath(manifest_dir),
        "calibration_manifest": filenames[1],
        "calibration_manifest_sha256": calibration["manifest_sha256"],
        "calibration_domain_counts": calibration["domain_counts"],
        "calibration_case_count": calibration["case_count"],
        "diagnostic_manifest": filenames[2],
        "diagnostic_manifest_sha256": loaded[filenames[2]]["manifest_sha256"],
        "evaluation_manifest": filenames[0],
        "evaluation_manifest_sha256": evaluation["manifest_sha256"],
        "evaluation_domain_counts": evaluation["domain_counts"],
        "evaluation_case_count": evaluation["case_count"],
        "calibration_evaluation_overlap_count": 0,
        "verified": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_roots",
        nargs=3,
        default=[
            "data/Kvasir-SEG",
            "data/CVC-ColonDB",
            "data/CVC-ClinicDB",
        ],
    )
    parser.add_argument(
        "--output_dir", default="manifests/locked"
    )
    parser.add_argument("--split_seed", type=int, default=42)
    args = parser.parse_args()
    hashes = build_locked_manifests(
        args.data_roots, args.output_dir, split_seed=args.split_seed
    )
    print(json.dumps(hashes, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
