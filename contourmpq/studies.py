"""Full-pool studies in Tables 1, 3, S2 and S3. Inputs are runner results.json files."""

import csv
import hashlib
import json
import math

import numpy as np

from .isic import EXPECTED, SEEDS
from .protocol import DOMAINS, METHODS, case_key, cohort_entries, read_json


# Table 1 uses foreground HD95. Every other distance here uses mask surfaces.
# The runner's boundary_f1 is Band F1, distinct from the holdout surface BF1.
PRIMARY = ("dice", "boundary_f1", "surface_hd95")
TABLE1 = ("dice", "boundary_f1", "hd95")
TABLE_S2 = ("dice", "iou", "boundary_f1", "surface_hd95", "assd", "nsd_3", "boundary_iou_3")
CONTEXT = ("uniform", "minmax", "percentile", "omse", "ptq4sam-s", "saq", "ahcq", "lampq", "contourmpq")
RUN_NAMES = {
    "uniform": "Uniform PTQ W3A3",
    "minmax": "MinMax* W3A3",
    "percentile": "Percentile* W3A3",
    "omse": "OMSE* W3A3",
    "ptq4sam-s": "PTQ4SAM-S* W3A3",
    "saq": "SAQ-SAM* W3A3",
    "ahcq": "AHCPTQ W3A3",
    "lampq": "LampQ-style Layer-wise MPQ",
    "contourmpq": "Boundary-Only MPQ",
    "global-mse": "Global-Logit-MSE MPQ",
    "inverse-slope": "Boundary-Displacement MPQ",
    "weighted-boundary": "Existing BL-Output",
}

# Digest of the sorted (dataset, case_id) pairs in each ISIC evaluation.
# This checks the identity of the actual scored rows, independently of metadata.
ISIC_KEYS = {
    43: "9274867f0cc8b42af446f455ba7f42798a1007d96d94c3cf759eec5fd20ba6c0",
    44: "ad6ad376fb648b6b7af86e2d3a61ca30646253aa7a16e91e59177068542f2db7",
    45: "9f963520c90ecb75198321bc5fd4b376887f16fec0d6520e30752b3a6fd826db",
}


def check_run(payload, method, seed, isic, radius=2):
    """Catch mislabeled runs before comparing methods or pairing cases."""
    if (payload["calibration_seed"] != seed or payload["split_seed"] != 42
            or payload["method"] != RUN_NAMES[method]):
        raise ValueError(f"Unexpected method or split for {method} seed {seed}")
    activation = payload.get("fixed_activation_bit") or payload.get("activation_bit")
    # LampQ's greedy solution targets three bits and can underspend the budget.
    budget = payload["target_avg_bits"] if method == "lampq" else payload["avg_bits"]
    if activation != 3 or not math.isclose(budget, 3.0, abs_tol=1e-9):
        raise ValueError(f"Wrong weight budget or activation width for {method}")
    if method in ("contourmpq", "inverse-slope"):
        metadata = payload["boundary_displacement"]
        if metadata["boundary_band_radius"] != radius or metadata["importance_uses_gt_mask"]:
            raise ValueError(f"Expected an FP32 pseudo-boundary at radius {radius}")
    if isic:
        pair = (payload["calibration_manifest_sha256"], payload["evaluation_manifest_sha256"])
        if pair != EXPECTED[seed]:
            raise ValueError("ISIC split hashes differ from the paper")


def case_scores(rows, metrics, seed, isic):
    """Keep the sample identifiers local. Return sorted, aligned arrays per domain."""
    if not rows:
        raise ValueError("Missing per-case metrics. Recompute predictions and evaluation.")
    records = {case_key(row): row for row in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate case in evaluation")
    if isic:
        encoded = json.dumps(sorted(records), separators=(",", ":")).encode()
        if len(rows) != 2562 or hashlib.sha256(encoded).hexdigest() != ISIC_KEYS[seed]:
            raise ValueError("Wrong ISIC evaluation cases")
    elif records.keys() != {case_key(row) for row in cohort_entries("full1960", seed)}:
        raise ValueError("Wrong Polyp evaluation cases")
    arrays = []
    for domain in (("ISIC2018",) if isic else DOMAINS):
        keys = sorted(k for k in records if k[0] == domain)
        values = np.array([[records[k][m] for m in metrics] for k in keys], dtype=np.float64)
        if not keys or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Missing or invalid case scores")
        for i, name in enumerate(metrics):
            if name not in ("hd95", "surface_hd95", "assd") and (values[:, i] > 1).any():
                raise ValueError(f"Out-of-range {name}")
        arrays.append(values)
    return arrays


def macro(arrays):
    """Appendix D. Equal weight per dataset after averaging its cases."""
    return np.mean([a.mean(axis=0) for a in arrays], axis=0)


def radius_interval(differences, metric, draws=20_000):
    """Appendix D, Table S3. Paired r=3 minus r=2 with draw-specific pools."""
    # Reproduce the archived per-metric stream and the order of RNG calls.
    label = f"4242:radius=3:subset=full1960:metric={metric}"
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    index = PRIMARY.index(metric)
    samples = np.empty(draws)
    for i in range(draws):
        occurrences = []
        for selected in rng.choice(SEEDS, size=len(SEEDS), replace=True):
            # Each occurrence resamples cases independently within each domain.
            # Subtracting matched rows first keeps both radii paired.
            means = []
            for domain in differences[selected]:
                values = domain[:, index]
                positions = rng.integers(0, len(values), size=len(values))
                means.append(values[positions].mean())
            occurrences.append(np.mean(means))
        samples[i] = np.mean(occurrences)
    return np.quantile(samples, [0.025, 0.975])


def rows_for(method, runs):
    # Use the single seed-43 FP32 reference once.
    keys = (43,) if method == "fp32" else SEEDS
    values = np.array([runs[method, s] for s in keys])
    return [(method, s, *v) for s, v in zip(keys, values)] + [
        (method, "mean", *values.mean(axis=0))
    ]


def aggregate(study, read, *, archived_fp32=False):
    """Validate complete experiments before writing any output.

    The CLI requires per-case scores, including the seed-43 FP32 predictions.
    The original Uniform archives kept only a cached FP32 macro. Allow that
    explicit archival input for auditing the original runs.
    """
    if study not in ("isic", "radius", "context"):
        raise ValueError(f"Unknown study {study}")
    isic = study == "isic"
    methods = {"isic": METHODS, "radius": ("r1", "r2", "r3", "r4"), "context": CONTEXT}[study]
    metrics = TABLE1 if study == "context" else PRIMARY
    runs, detailed, differences = {}, {}, {}
    for seed in SEEDS:
        for name in methods:
            data = read(name, seed)
            radius = int(name[1]) if study == "radius" else 2
            method = "contourmpq" if study == "radius" else name
            check_run(data, method, seed, isic, radius)
            scores = case_scores(data["final_per_case"], metrics, seed, isic)
            runs[name, seed] = macro(scores)
            if name == "uniform" and seed == 43:
                if archived_fp32:
                    values = np.array([data["baseline"][f"mean_{m}"] for m in metrics])
                    if not np.isfinite(values).all():
                        raise ValueError("Invalid archived FP32 reference")
                    runs["fp32", seed] = values
                else:
                    runs["fp32", seed] = macro(case_scores(data["baseline_per_case"], metrics, seed, isic))
            if study == "context" and name in ("ahcq", "contourmpq"):
                detailed[name, seed] = macro(case_scores(data["final_per_case"], TABLE_S2, seed, False))
            if name == "r2":
                reference = scores
            if name == "r3":
                differences[seed] = [a - b for a, b in zip(scores, reference)]

    def table(labels, values, columns):
        rows = [("method", "seed", *columns)]
        for label in labels:
            rows.extend(rows_for(label, values))
        return rows

    labels = methods if study == "radius" else ("fp32", *methods)
    files = {f"{study}.csv": table(labels, runs, metrics)}
    if study == "context":
        files["table_s2.csv"] = table(("ahcq", "contourmpq"), detailed, TABLE_S2)
    if study == "radius":
        point = np.mean([macro(differences[s]) for s in SEEDS], axis=0)
        files["radius_3_minus_2.csv"] = [
            ("metric", "change", "ci025", "ci975"),
            *((m, v, *radius_interval(differences, m)) for m, v in zip(PRIMARY, point)),
        ]
    return files


def summarize_study(study, runs, output):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")

    def read(name, seed):
        return read_json(runs / f"{name}-seed{seed}" / "results" / "results.json")

    files = aggregate(study, read)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in files.items():
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)
