import shlex
import sys
from pathlib import Path

import pytest

from contourmpq.__main__ import main
from contourmpq.protocol import LOCKED, ROOT


def runner_args(tmp_path, method="contourmpq", seed="43", device="cuda:0"):
    return [
        "run", "--dry-run", "--method", method, "--seed", seed, "--device", device,
        "--data-root", str(tmp_path / "Polyp data"), "--checkpoint", str(tmp_path / "weights.pth"),
        "--output", str(tmp_path / "new output"),
    ]


def option(command, flag, count=1):
    start = command.index(flag) + 1
    return command[start] if count == 1 else command[start:start + count]


def test_dry_run_uses_locked_mpq_protocol_without_outputs(tmp_path, capsys):
    assert main(runner_args(tmp_path, seed="54", device="cuda:2")) == 0
    command = shlex.split(capsys.readouterr().out)
    assert command[:3] == [sys.executable, "-u", str(ROOT / "pilot_dual" / "quant_bl_marginal.py")]
    assert option(command, "--device") == "cuda:2"
    assert option(command, "--calibration_seed") == "54"
    assert option(command, "--locked_manifest_dir") == str(LOCKED)
    assert option(command, "--target_avg_bits") == "3.0"
    assert option(command, "--fixed_activation_bit") == "3"
    assert option(command, "--allocation_solver") == "dp"
    assert option(command, "--fisher_mode") == "boundary_only_probe"
    assert option(command, "--boundary_band_radius") == "2"
    assert option(command, "--eval_scope") == "all_non_calibration"
    assert option(command, "--eval_exclude_calibration_sizes", 3) == ["11", "11", "10"]
    assert option(command, "--medsam_ckpt") == str(tmp_path / "weights.pth")
    assert Path(option(command, "--data_roots")).parent == tmp_path / "Polyp data"
    assert Path(option(command, "--output_dir")).parent == tmp_path / "new output"
    assert not list(tmp_path.iterdir())


def test_uniform_dry_run_uses_its_own_runner(tmp_path, capsys):
    assert main(runner_args(tmp_path, method="uniform")) == 0
    command = shlex.split(capsys.readouterr().out)
    assert Path(command[2]).name == "baseline_uniform_ptq.py"
    assert option(command, "--bit") == option(command, "--activation_bit") == "3"
    assert "--allocation_solver" not in command


@pytest.mark.parametrize(("arguments", "message"), [
    ({"method": "unknown"}, "invalid choice"),
    ({"seed": "42"}, "invalid choice"),
    ({"device": "cpu"}, "explicit visible GPU index"),
    ({"device": "cuda"}, "explicit visible GPU index"),
])
def test_dry_run_rejects_invalid_arguments(tmp_path, capsys, arguments, message):
    with pytest.raises(SystemExit) as error:
        main(runner_args(tmp_path, **arguments))
    assert error.value.code == 2
    capture = capsys.readouterr()
    assert message in capture.err
    assert not capture.out
