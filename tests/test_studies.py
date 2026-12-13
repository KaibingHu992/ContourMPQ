"""Exercise paper CLI routes on CPU, without a checkpoint or patient data."""

import csv
import json
import shlex
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from contourmpq import isic, studies
from contourmpq.__main__ import main


def dry_run(root, *options, method="contourmpq", seed=43):
    return [
        "run", "--dry-run", "--method", method, "--seed", str(seed), "--device", "cuda:0",
        "--checkpoint", str(root / "weights"), "--data-root", str(root / "inputs"),
        "--output", str(root / "runs"), *options,
    ]


@pytest.mark.parametrize("method", studies.METHODS)
def test_isic_runner_uses_one_domain(tmp_path, capsys, method):
    assert main(dry_run(tmp_path, "--dataset", "isic", method=method, seed=45)) == 0
    cmd = shlex.split(capsys.readouterr().out)
    for flag, value in {
        "--dataset_names": "ISIC2018", "--data_roots": str(tmp_path / "inputs"),
        "--cal_sizes": "32", "--calibration_seed": "45", "--eval_exclude_calibration_sizes": "32",
        "--locked_manifest_dir": str(tmp_path / "runs" / "splits"),
    }.items():
        assert cmd[cmd.index(flag) + 1] == value
    assert ("--pi_r" in cmd) == (method != "uniform")
    assert "--boundary_radius_sensitivity" not in cmd
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("method,seed,flags", [
    ("uniform", 43, ["--radius", "2"]),
    ("contourmpq", 46, ["--radius", "3"]),
    ("contourmpq", 43, ["--dataset", "isic", "--radius", "1"]),
    ("global-mse", 46, ["--dataset", "isic"]),
])
def test_protocols_are_separate(tmp_path, method, seed, flags):
    with pytest.raises(SystemExit) as err:
        main(dry_run(tmp_path, *flags, method=method, seed=seed))
    assert err.value.code == 2
    assert not list(tmp_path.iterdir())


def test_runner_parsers_reach_manifest_check(tmp_path, monkeypatch, capsys):
    for dependency in ("torch", "torchvision", "timm", "brevitas"):
        pytest.importorskip(dependency)
    from pilot_dual import baseline_uniform_ptq, quant_bl_marginal, quant_protocol

    class Received(Exception):
        pass

    def capture(args):
        raise Received(args)

    # Stop before touching the dataset, initializing CUDA or writing results.
    monkeypatch.setattr(quant_protocol, "_EVALUATION_RUNTIME", quant_protocol.get_evaluation_runtime())
    for method, flags in [
        *((m, ["--dataset", "isic"]) for m in studies.METHODS),
        *(("contourmpq", ["--radius", str(r)]) for r in range(1, 5)),
    ]:
        assert main(dry_run(tmp_path, *flags, method=method)) == 0
        cmd = shlex.split(capsys.readouterr().out)
        module = baseline_uniform_ptq if method == "uniform" else quant_bl_marginal
        monkeypatch.setattr(module, "_git_state", lambda: {"tree_clean": True})
        monkeypatch.setattr(module, "verify_paper_draw", capture)
        monkeypatch.setattr(sys, "argv", cmd[2:])
        with pytest.raises(Received) as err:
            module.main()
        args = err.value.args[0]
        if "--radius" in flags:
            assert args.boundary_radius_sensitivity
            assert args.boundary_band_radius == int(flags[-1])
            if args.boundary_band_radius != 2:
                monkeypatch.setattr(sys, "argv", [a for a in cmd[2:] if a != "--boundary_radius_sensitivity"])
                with pytest.raises(ValueError, match="boundary_band_radius=2"):
                    module.main()
        else:
            assert args.dataset_names == ["ISIC2018"]
    assert not list(tmp_path.iterdir())


def test_isic_runtime_rejects_edits_and_wrong_exclusion(tmp_path, monkeypatch):
    args = SimpleNamespace(data_roots=["inputs"], split_seed=42, cal_sizes=[32], calibration_seed=43,
                           calibration_order="balanced", cal_bs=1, eval_bs=1, eval_scope="all_non_calibration",
                           eval_exclude_calibration_sizes=[32], locked_manifest_dir=tmp_path)
    monkeypatch.setattr(isic, "open_dataset", lambda root: SimpleNamespace(img_files=["a", "b"]))
    pair = [isic._manifest(["a", "b"], [i], 43, str(i)) for i in range(2)]
    monkeypatch.setattr(isic, "verified_draw", lambda images, seed: pair)
    for key, data in zip(("calibration", "evaluation_all_noncal"), pair):
        (tmp_path / f"seed43_{key}.json").write_text(json.dumps(data))
    assert isic.verify_runtime(args)["evaluation_manifest_sha256"] == pair[1]["manifest_sha256"]
    (tmp_path / "seed43_calibration.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest differs"):
        isic.verify_runtime(args)
    args.eval_exclude_calibration_sizes = [31]
    with pytest.raises(ValueError, match="Cal32"):
        isic.verify_runtime(args)


def fake_cases():
    return [
        {"dataset": d, "case_id": str(i), "dice": float(d == "Kvasir"), "iou": 0.5,
         "boundary_f1": 0.25, "hd95": 10.0, "surface_hd95": 20.0, "assd": 4.0,
         "nsd_3": 0.4, "boundary_iou_3": 0.1}
        for d in studies.DOMAINS for i in range(2 if d == "Kvasir" else 1)
    ]


def test_context_end_to_end_and_metric_definitions(tmp_path, monkeypatch):
    monkeypatch.setattr(studies, "cohort_entries", lambda cohort, seed: fake_cases())
    output = tmp_path / "tables"
    for method in studies.CONTEXT:
        for seed in studies.SEEDS:
            path = tmp_path / f"{method}-seed{seed}" / "results"
            path.mkdir(parents=True)
            data = {
                "split_seed": 42, "calibration_seed": seed, "method": studies.RUN_NAMES[method],
                "activation_bit": 3, "avg_bits": 2.98 if method == "lampq" else 3, "target_avg_bits": 3,
                "boundary_displacement": {"boundary_band_radius": 2, "importance_uses_gt_mask": False},
                "final_per_case": list(reversed(fake_cases())),
                "baseline_per_case": fake_cases() if method == "uniform" and seed == 43 else None,
            }
            (path / "results.json").write_text(json.dumps(data))
    args = ["study", "context", "--runs", str(tmp_path), "--output", str(output)]
    assert main(args) == 0
    with (output / "context.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["seed"] for r in rows if r["method"] == "fp32"] == ["43", "mean"]
    assert len(rows) == 2 + 4 * 9
    assert float(rows[-1]["dice"]) == pytest.approx(1 / 3)
    assert float(rows[-1]["hd95"]) == 10
    with (output / "table_s2.csv").open() as stream:
        assert float(next(csv.DictReader(stream))["surface_hd95"]) == 20
    with pytest.raises(SystemExit):
        main(args)


def test_reject_duplicate_misaligned_or_nonfinite(monkeypatch):
    monkeypatch.setattr(studies, "cohort_entries", lambda cohort, seed: fake_cases())
    for change, error in [({"case_id": "1"}, "Duplicate"), ({"case_id": "9"}, "Wrong Polyp"),
                          ({"dice": np.nan}, "invalid"), ({"dice": 2}, "Out-of-range")]:
        rows = fake_cases()
        rows[0].update(change)
        with pytest.raises(ValueError, match=error):
            studies.case_scores(rows, studies.PRIMARY, 43, False)
    with pytest.raises(ValueError, match="ISIC"):
        studies.case_scores(fake_cases(), studies.PRIMARY, 43, True)


def test_radius_interval_keeps_case_pairing_and_equal_domain_weights():
    diff = {s: [np.full((n, 3), delta) for n, delta in ((4, -1), (3, 2), (2, 5))] for s in studies.SEEDS}
    assert studies.radius_interval(diff, "surface_hd95", 50) == pytest.approx([2, 2])
    diff[44][0][2, 1] += 3
    a = studies.radius_interval(diff, "boundary_f1", 300)
    assert a[1] > a[0]
    assert np.array_equal(a, studies.radius_interval(diff, "boundary_f1", 300))


def test_isic_requires_exact_manifests_and_includes_fp32_only_once(monkeypatch):
    def read(method, seed):
        calibration, evaluation = isic.EXPECTED[seed]
        return {
            "calibration_seed": seed, "split_seed": 42, "method": studies.RUN_NAMES[method],
            "avg_bits": 3, "activation_bit": 3,
            "calibration_manifest_sha256": calibration, "evaluation_manifest_sha256": evaluation,
            "boundary_displacement": {"boundary_band_radius": 2, "importance_uses_gt_mask": False},
            "final_per_case": 0.5, "baseline_per_case": 0.9 if seed == 43 else None,
        }

    def scores(rows, metrics, seed, isic):
        assert isic and rows is not None
        return [np.full((2, len(metrics)), rows)]

    monkeypatch.setattr(studies, "case_scores", scores)
    rows = studies.aggregate("isic", read)["isic.csv"]
    assert len(rows) == 1 + 2 + 4 * 5
    assert rows[1][:2] == ("fp32", 43)
    assert rows[2][2:] == pytest.approx([0.9] * 3)
    bad = read("uniform", 43)
    bad["evaluation_manifest_sha256"] = isic.EXPECTED[44][1]
    with pytest.raises(ValueError, match="hashes"):
        studies.check_run(bad, "uniform", 43, True)


def test_sensitivity_checks_radius_and_pairs_rows_by_key(monkeypatch):
    monkeypatch.setattr(studies, "cohort_entries", lambda cohort, seed: fake_cases())

    def read(name, seed):
        radius = int(name[1])
        rows = fake_cases()
        for r in rows:
            r["surface_hd95"] -= radius
        return {
            "split_seed": 42, "calibration_seed": seed, "method": studies.RUN_NAMES["contourmpq"],
            "avg_bits": 3, "fixed_activation_bit": 3,
            "boundary_displacement": {"boundary_band_radius": radius, "importance_uses_gt_mask": False},
            "final_per_case": rows if radius % 2 else rows[::-1],
        }

    original = studies.radius_interval
    monkeypatch.setattr(studies, "radius_interval", lambda diff, m: original(diff, m, draws=20))
    tables = studies.aggregate("radius", read)
    assert len(tables["radius.csv"]) == 17
    assert tables["radius_3_minus_2.csv"][-1][1:] == pytest.approx([-1, -1, -1])
    assert tables["radius_3_minus_2.csv"][1][1:] == pytest.approx([0, 0, 0])
    with pytest.raises(ValueError, match="radius"):
        studies.check_run(read("r3", 43), "contourmpq", 43, False, 2)


@pytest.mark.parametrize("meta, command", [
    ({"dataset": "isic"}, "study isic"), ({"sensitivity_radius": 3}, "study radius")
])
def test_holdout_scorer_does_not_mix_band_and_surface_results(tmp_path, meta, command):
    from contourmpq.scoring import score_run

    (tmp_path / "run.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=command):
        score_run(tmp_path, tmp_path, "holdout1249", False, tmp_path / "output.csv")
