import argparse

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")

from pilot_dual.evaluation_acceleration import assert_metric_parity  # noqa: E402
from pilot_dual import quant_bl_marginal as quant  # noqa: E402
from pilot_dual.quant_protocol import add_quant_protocol_args, resolve_quant_protocol  # noqa: E402


def _runtime_args(scope):
    parser = argparse.ArgumentParser()
    add_quant_protocol_args(parser)
    cli = ['--protocol', 'ptq_only', '--eval_scope', scope]
    if scope == 'all_non_calibration':
        cli.extend(['--eval_exclude_calibration_sizes', '2'])
    args = parser.parse_args(cli)
    args.recovery_steps = 0
    args.ft_epochs = 0
    resolve_quant_protocol(args)
    return args


@pytest.fixture(autouse=True)
def _restore_default_evaluation_runtime():
    yield
    _runtime_args('heldout_20pct')


def test_fast_metrics_match_existing_metrics():
    rng = np.random.default_rng(7)
    pairs = [
        (np.zeros((32, 32), dtype=np.uint8), np.zeros((32, 32), dtype=np.uint8)),
        (np.ones((32, 32), dtype=np.uint8), np.zeros((32, 32), dtype=np.uint8)),
        ((rng.random((32, 32)) > 0.7).astype(np.uint8),
         (rng.random((32, 32)) > 0.65).astype(np.uint8)),
    ]
    for prediction, ground_truth in pairs:
        assert_metric_parity(prediction, ground_truth)


def test_packed_prediction_round_trip(tmp_path):
    prediction = np.zeros((17, 19), dtype=np.uint8)
    prediction[2:13, 5:16] = 1
    path = tmp_path / 'prediction.npz'
    quant._save_packed_prediction(str(path), prediction)
    restored = quant._load_packed_prediction(str(path))
    assert np.array_equal(restored, prediction)


def test_calibration_fingerprint_ignores_eval_population():
    source = {
        'split_seed': 42,
        'calibration_seed': 43,
        'datasets': {'A': {'total': 10, 'cal': 2, 'cal_sha1': 'same', 'eval_sha1': 'old'}},
    }
    current = {
        'split_seed': 42,
        'calibration_seed': 43,
        'datasets': {'A': {'total': 10, 'cal': 2, 'cal_sha1': 'same', 'eval_sha1': 'new'}},
    }
    assert quant.calibration_fingerprint_matches(source, current)
    current['datasets']['A']['cal_sha1'] = 'different'
    assert not quant.calibration_fingerprint_matches(source, current)


def test_all_non_calibration_is_exact_complement(monkeypatch):
    class DummyDataset:
        def __init__(self, root, bbox_shift=0, image_size=1024):
            self.root = root

        def __len__(self):
            return 10

        def __getitem__(self, index):
            return {'index': index}

    monkeypatch.setattr(quant, 'PolypDataset', DummyDataset)
    _runtime_args('all_non_calibration')
    per_cal, per_eval, _, _, _ = quant.build_loaders(
        ['root'], ['domain'], [2], 1, 1, 1, 1,
        split_seed=42, loader_seed=42, nw=0, calibration_seed=43,
    )
    calibration = set(per_cal[0].dataset.indices)
    evaluation = set(per_eval[0].dataset.indices)
    fingerprint = quant.split_fingerprint(
        ['root'], ['domain'], [2], split_seed=42, calibration_seed=43
    )
    assert fingerprint['datasets']['domain']['eval'] == 8
    assert fingerprint['datasets']['domain']['excluded_calibration_count'] == 2
    assert len(calibration) == 2
    assert len(evaluation) == 8
    assert not calibration.intersection(evaluation)
    assert calibration.union(evaluation) == set(range(10))


def test_fixed_prefix_limit_is_independent_of_eval_batch_size(monkeypatch):
    class DummyDataset:
        def __init__(self, root, bbox_shift=0, image_size=1024):
            pass

        def __len__(self):
            return 10

        def __getitem__(self, index):
            return {'index': index}

    monkeypatch.setattr(quant, 'PolypDataset', DummyDataset)
    parser = argparse.ArgumentParser()
    add_quant_protocol_args(parser)
    args = parser.parse_args([
        '--protocol', 'ptq_only',
        '--eval_sample_limits_per_dataset', '1',
    ])
    args.recovery_steps = 0
    args.ft_epochs = 0
    resolve_quant_protocol(args)
    observed = []
    for batch_size in (1, 2, 4):
        _, per_eval, _, _, _ = quant.build_loaders(
            ['root'], ['domain'], [2], 1, 1, batch_size, 1,
            split_seed=42, loader_seed=42, nw=0, calibration_seed=43,
        )
        observed.append(list(per_eval[0].dataset.indices))
    assert observed[0] == observed[1] == observed[2]
    assert len(observed[0]) == 1
    assert per_eval[0].eval_metadata['evaluation_population_count'] == 2
    assert per_eval[0].eval_metadata['debug_sample_limit'] == 1


def test_full_complement_rejected_for_training_protocol():
    parser = argparse.ArgumentParser()
    add_quant_protocol_args(parser)
    args = parser.parse_args(['--eval_scope', 'all_non_calibration'])
    args.recovery_steps = 100
    args.ft_epochs = 20
    try:
        resolve_quant_protocol(args)
    except ValueError as exc:
        assert 'ptq_only' in str(exc)
    else:
        raise AssertionError('training protocol accepted all_non_calibration')
