"""Rebuild the Polyp holdout tables and paired effects from case scores."""

import csv

import numpy as np

from .protocol import (
    COMPARATORS, DOMAINS, EFFECTS, FIXED, LABELS, METRICS, PLOT_METRICS, SEEDS,
    case_key, cohort_entries,
)


RESAMPLES = 20_000
RNG_SEED = 42046


def load_scores(path, cases):
    by_case = {}
    columns = {"dataset", "case_id", *METRICS}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = columns.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing score columns in {path}: {', '.join(sorted(missing))}")
        for row in reader:
            if any(row[column] is None for column in columns):
                raise ValueError(f"Incomplete score row at {path}:{reader.line_num}")
            key = case_key(row)
            if key in by_case:
                raise ValueError(f"Duplicate case {key} in {path}")
            by_case[key] = [float(row[metric]) for metric in METRICS]
    if by_case.keys() != set(cases):
        raise ValueError(f"{path} does not match the fixed 1,249-case holdout.")
    values = np.asarray([by_case[key] for key in cases], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite metric value in {path}")
    return values


def weights(draws, count):
    frequencies = np.zeros((len(draws), count), dtype=np.float64)
    np.add.at(frequencies, (np.arange(len(draws))[:, None], draws), 1)
    return frequencies / draws.shape[1]


def bootstrap(values, positions):
    """Resample calibration draws and cases while keeping all methods paired."""
    rng = np.random.default_rng(RNG_SEED)
    n_draws, _, n_effects = values.shape
    samples = []
    for start in range(0, RESAMPLES, 250):
        batch = min(250, RESAMPLES - start)
        seed_weights = weights(rng.integers(n_draws, size=(batch, n_draws)), n_draws)
        draws = []
        for index in positions:
            case_weights = weights(rng.integers(len(index), size=(batch, len(index))), len(index))
            selected = values[:, index, :].swapaxes(0, 1).reshape(len(index), -1)
            per_seed = (case_weights @ selected).reshape(batch, n_draws, n_effects)
            draws.append((per_seed * seed_weights[:, :, None]).sum(axis=1))
        samples.append(np.stack(draws, axis=1))
    samples = np.concatenate(samples, axis=0)
    domain_ci = np.percentile(samples, [2.5, 97.5], axis=0)
    macro_ci = np.percentile(samples.mean(axis=1), [2.5, 97.5], axis=0)
    return domain_ci, macro_ci


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def summarize_holdout(scores_dir, output):
    if output.exists():
        raise ValueError(f"Choose a new output directory. Already exists: {output}")
    cases = [case_key(entry) for entry in cohort_entries()]
    domains = np.asarray([domain for domain, _ in cases])
    positions = [np.flatnonzero(domains == domain) for domain in DOMAINS]
    scores = {}
    macro_rows, domain_rows = [], []
    for method, label in LABELS.items():
        if method in FIXED:
            values = load_scores(scores_dir / f"{method}.csv", cases)[None, ...]
            draws = 0
        else:
            values = np.stack([
                load_scores(scores_dir / f"{method}-seed{seed}.csv", cases) for seed in SEEDS
            ])
            draws = len(SEEDS)
        scores[method] = values
        by_domain = np.stack([values[:, index, :].mean(axis=(0, 1)) for index in positions])
        macro_rows.append((label, len(cases), draws, *by_domain.mean(axis=0)))
        domain_rows.extend(
            (label, domain, len(index), draws, *mean)
            for domain, index, mean in zip(DOMAINS, positions, by_domain)
        )

    directions = np.array([100, 1, 1, -1, -1, 1, 1])
    paired = np.concatenate(
        [(scores["contourmpq"] - scores[method]) * directions for method in COMPARATORS],
        axis=-1,
    )
    per_domain = np.stack([paired[:, index, :].mean(axis=1) for index in positions], axis=1)
    per_draw = per_domain.mean(axis=1)
    means = per_draw.mean(axis=0)
    domain_ci, macro_ci = bootstrap(paired, positions)

    paired_rows, appendix_rows = [], []
    for method_index, method in enumerate(COMPARATORS):
        for metric_index, label in enumerate(EFFECTS):
            col = method_index * len(METRICS) + metric_index
            estimates = (means[col], *macro_ci[:, col])
            appendix_rows.append((
                LABELS[method], label, *estimates, len(cases), len(SEEDS), RESAMPLES, RNG_SEED,
            ))
            if metric_index in PLOT_METRICS:
                paired_rows.append((
                    LABELS[method], label, len(cases), len(SEEDS), *estimates,
                    RESAMPLES, RNG_SEED, *per_draw[:, col],
                ))
    global_mse_start = COMPARATORS.index("global-mse") * len(METRICS)
    dataset_cols = [global_mse_start + metric for metric in PLOT_METRICS]
    dataset_rows = []
    for domain_idx, domain in enumerate(DOMAINS):
        for metric_idx, col in zip(PLOT_METRICS, dataset_cols):
            dataset_rows.append((
                domain, len(positions[domain_idx]), len(SEEDS), EFFECTS[metric_idx],
                per_domain[:, domain_idx, col].mean(), *domain_ci[:, domain_idx, col],
                RESAMPLES, RNG_SEED,
            ))

    output.mkdir(parents=True)
    write_csv(output / "table-2-polyp-holdout1249.csv",
              ("method", "cases", "calibration_draws", *METRICS), macro_rows)
    write_csv(output / "table-3-polyp-holdout1249.csv",
              ("method", "dataset", "cases", "calibration_draws", *METRICS), domain_rows)
    write_csv(output / "paired-holdout-effects.csv",
              ("reference", "effect", "cases", "calibration_draws", "mean", "ci_low", "ci_high",
               "resamples", "rng_seed", *(f"seed_{seed}" for seed in SEEDS)), paired_rows)
    write_csv(output / "dataset-holdout-effects.csv",
              ("dataset", "cases", "calibration_draws", "effect", "mean", "ci_low", "ci_high",
               "resamples", "rng_seed"), dataset_rows)
    write_csv(
        output / "dataset-holdout-draws.csv",
        ("dataset", "seed", *(EFFECTS[metric] for metric in PLOT_METRICS)),
        (
            (domain, seed, *per_domain[draw_idx, domain_idx, dataset_cols])
            for domain_idx, domain in enumerate(DOMAINS)
            for draw_idx, seed in enumerate(SEEDS)
        ),
    )
    write_csv(output / "appendix-holdout-intervals.csv",
              ("comparator", "effect", "mean", "ci_low", "ci_high", "cases", "calibration_draws",
               "resamples", "rng_seed"), appendix_rows)
    print(f"Wrote the 1,249-case holdout tables and paired intervals to {output}")
