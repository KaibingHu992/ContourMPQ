import csv

import numpy as np
import pytest

from contourmpq import analysis
from contourmpq.protocol import METRICS


def test_paired_bootstrap_matches_direct_resampling(monkeypatch):
    monkeypatch.setattr(analysis, "RESAMPLES", 257)
    first = np.array([[1, 3, 20], [5, 7, 28]])
    effects = np.stack((first, 2 * first + 1), axis=-1)
    groups = (np.array([0, 1]), np.array([2]))
    rng = np.random.default_rng(analysis.RNG_SEED)
    samples = []
    for batch in (250, 7):
        seeds = rng.integers(2, size=(batch, 2))
        cases = [group[rng.integers(len(group), size=(batch, len(group)))] for group in groups]
        for index, seed in enumerate(seeds):
            samples.append([effects[seed[:, None], case[index]].mean(axis=(0, 1)) for case in cases])
    expected = np.asarray(samples)

    domain_ci, macro_ci = analysis.bootstrap(effects, groups)
    np.testing.assert_allclose(domain_ci, np.percentile(expected, [2.5, 97.5], axis=0))
    np.testing.assert_allclose(macro_ci, np.percentile(expected.mean(axis=1), [2.5, 97.5], axis=0))
    np.testing.assert_allclose(macro_ci[:, 1], 2 * macro_ci[:, 0] + 1)
    for actual, repeat in zip((domain_ci, macro_ci), analysis.bootstrap(effects, groups)):
        np.testing.assert_array_equal(actual, repeat)


def write_scores(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def test_score_csv_preserves_requested_case_order(tmp_path):
    path = tmp_path / "scores.csv"
    columns = ("dataset", "case_id", *METRICS)
    cases = [("Kvasir", "first"), ("Kvasir", "second")]
    first = [1] * len(METRICS)
    second = [2] * len(METRICS)
    write_scores(path, columns, [(*cases[1], *second), (*cases[0], *first)])
    np.testing.assert_array_equal(analysis.load_scores(path, cases), [first, second])


@pytest.mark.parametrize(("error", "message"), [
    ("missing header", "Missing score columns.*bf1_surface2"),
    ("short row", "Incomplete score row"),
    ("duplicate", "Duplicate case"),
    ("wrong case", "does not match the fixed 1,249-case holdout"),
    ("non-finite", "Non-finite metric value"),
])
def test_invalid_score_csv_is_rejected(tmp_path, error, message):
    path = tmp_path / "scores.csv"
    columns = ["dataset", "case_id", *METRICS]
    rows = [["Kvasir", "first", *([1] * len(METRICS))]]
    if error == "missing header":
        columns.remove("bf1_surface2")
        rows[0].pop()
    elif error == "short row":
        rows[0].pop()
    elif error == "duplicate":
        rows.append(rows[0])
    elif error == "wrong case":
        rows[0][1] = "second"
    elif error == "non-finite":
        rows[0][-1] = "nan"

    write_scores(path, columns, rows)
    with pytest.raises(ValueError, match=message):
        analysis.load_scores(path, [("Kvasir", "first")])
