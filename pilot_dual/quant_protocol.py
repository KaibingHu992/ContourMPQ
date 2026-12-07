"""Shared protocol flags for PTQ-only vs +MedSAM-FT experiments."""

from __future__ import annotations


_EVALUATION_RUNTIME = {
    "scope": "heldout_20pct",
    "metric_workers": 0,
    "max_pending_metrics": 0,
    "prediction_dir": None,
    "prediction_key": None,
    "resume_predictions": False,
    "persistent_workers": True,
    "prefetch_factor": 2,
    "non_blocking": True,
    "empty_cache": False,
    'exclude_calibration_sizes': None,
    'sample_limits_per_dataset': None,
}

import os


def add_quant_protocol_args(parser):
    parser.add_argument(
        "--protocol",
        choices=["medsam_ft", "ptq_only"],
        default="medsam_ft",
        help=(
            "Experiment protocol. medsam_ft keeps the historical recovery + full fine-tune path; "
            "ptq_only disables recovery and full fine-tune and evaluates immediately after quantization."
        ),
    )
    parser.add_argument(
        "--skip_recovery",
        action="store_true",
        help="Skip the shared MedSAM QAT/recovery stage after quantization.",
    )
    parser.add_argument(
        "--skip_ft",
        action="store_true",
        help="Skip the shared MedSAM full fine-tune stage after quantization/recovery.",
    )
    parser.add_argument(
        "--formal_ptq",
        action="store_true",
        help=(
            "Fail closed unless this is a complete PTQ-only evaluation: protocol=ptq_only, "
            "eval_bs=1, no debug evaluation limit, and no pre-existing results.json."
        ),
    )
    parser.add_argument(
        '--eval_scope',
        choices=['heldout_20pct', 'all_non_calibration'],
        default='heldout_20pct',
        help='Evaluation population; all_non_calibration is PTQ-only.',
    )
    parser.add_argument('--eval_metric_workers', type=int, default=0)
    parser.add_argument('--eval_max_pending_metrics', type=int, default=0)
    parser.add_argument('--eval_exclude_calibration_sizes', nargs='+', type=int, default=None)
    parser.add_argument(
        '--eval_sample_limits_per_dataset',
        nargs='+',
        type=int,
        default=None,
        help='Debug-only fixed prefix sizes used for batch-size parity benchmarks.',
    )
    parser.add_argument('--eval_prediction_dir', default=None)
    parser.add_argument('--eval_prediction_key', default=None)
    parser.add_argument('--eval_resume_predictions', action='store_true')
    parser.add_argument('--eval_prefetch_factor', type=int, default=2)
    parser.add_argument('--no_eval_persistent_workers', dest='eval_persistent_workers',
                        action='store_false')
    parser.add_argument('--eval_blocking_transfer', dest='eval_non_blocking',
                        action='store_false')
    parser.set_defaults(eval_persistent_workers=True, eval_non_blocking=True)


def resolve_quant_protocol(args):
    if getattr(args, "protocol", "medsam_ft") == "ptq_only":
        args.skip_recovery = True
        args.skip_ft = True
    if getattr(args, "recovery_steps", 0) <= 0:
        args.skip_recovery = True
    if getattr(args, "ft_epochs", 0) <= 0:
        args.skip_ft = True
    recovery_used = not bool(getattr(args, "skip_recovery", False))
    ft_used = not bool(getattr(args, "skip_ft", False))
    eval_scope = getattr(args, 'eval_scope', 'heldout_20pct')
    if eval_scope == 'all_non_calibration' and getattr(args, 'protocol', 'medsam_ft') != 'ptq_only':
        raise ValueError('--eval_scope all_non_calibration requires --protocol ptq_only')
    metric_workers = int(getattr(args, 'eval_metric_workers', 0))
    max_pending = int(getattr(args, 'eval_max_pending_metrics', 0))
    prefetch_factor = int(getattr(args, 'eval_prefetch_factor', 2))
    if metric_workers < 0 or max_pending < 0:
        raise ValueError('Evaluation worker and queue counts cannot be negative')
    if prefetch_factor <= 0:
        raise ValueError('--eval_prefetch_factor must be positive')
    prediction_dir = getattr(args, 'eval_prediction_dir', None)
    prediction_key = getattr(args, 'eval_prediction_key', None)
    if prediction_dir and not prediction_key:
        raise ValueError('--eval_prediction_dir requires --eval_prediction_key')
    if getattr(args, 'eval_resume_predictions', False) and not prediction_dir:
        raise ValueError('--eval_resume_predictions requires --eval_prediction_dir')
    exclude_sizes = getattr(args, 'eval_exclude_calibration_sizes', None)
    sample_limits = getattr(args, 'eval_sample_limits_per_dataset', None)
    if eval_scope == 'all_non_calibration' and exclude_sizes is None:
        raise ValueError(
            '--eval_scope all_non_calibration requires '
            '--eval_exclude_calibration_sizes with the actual accessed counts'
        )
    if exclude_sizes is not None and any(int(value) < 0 for value in exclude_sizes):
        raise ValueError('--eval_exclude_calibration_sizes cannot contain negatives')
    if sample_limits is not None and any(int(value) <= 0 for value in sample_limits):
        raise ValueError('--eval_sample_limits_per_dataset values must be positive')
    _EVALUATION_RUNTIME.update({
        'scope': eval_scope,
        'metric_workers': metric_workers,
        'max_pending_metrics': max_pending,
        'prediction_dir': prediction_dir,
        'prediction_key': prediction_key,
        'resume_predictions': bool(getattr(args, 'eval_resume_predictions', False)),
        'persistent_workers': bool(getattr(args, 'eval_persistent_workers', True)),
        'prefetch_factor': prefetch_factor,
        'non_blocking': bool(getattr(args, 'eval_non_blocking', True)),
        'empty_cache': bool(getattr(args, 'eval_empty_cache', False)),
        'exclude_calibration_sizes': (
            None if exclude_sizes is None else [int(value) for value in exclude_sizes]
        ),
        'sample_limits_per_dataset': (
            None if sample_limits is None else [int(value) for value in sample_limits]
        ),
    })
    return recovery_used, ft_used


def get_evaluation_runtime():
    return dict(_EVALUATION_RUNTIME)


def validate_formal_ptq_protocol(args, recovery_used=False, ft_used=False):
    """Fail closed for complete PTQ-only evaluations without changing legacy defaults."""
    formal = bool(getattr(args, "formal_ptq", False))
    if not formal:
        return {"formal_ptq": False}
    if getattr(args, "protocol", None) != "ptq_only":
        raise ValueError("--formal_ptq requires --protocol ptq_only")
    if recovery_used or ft_used:
        raise ValueError("--formal_ptq forbids recovery and full fine-tuning")
    if int(getattr(args, "eval_bs", -1)) != 1:
        raise ValueError("--formal_ptq requires --eval_bs 1")
    if getattr(args, "max_eval_batches", None) is not None:
        raise ValueError("--formal_ptq forbids --max_eval_batches")
    if getattr(args, "eval_sample_limits_per_dataset", None) is not None:
        raise ValueError("--formal_ptq forbids --eval_sample_limits_per_dataset")
    output_dir = getattr(args, "output_dir", None)
    if not output_dir:
        raise ValueError("--formal_ptq requires an explicit output directory")
    result_path = os.path.join(os.path.abspath(output_dir), "results.json")
    if os.path.exists(result_path):
        raise FileExistsError(
            f"Formal result already exists and will not be overwritten: {result_path}"
        )
    calibration_seed = getattr(args, "calibration_seed", None)
    calibration_order = getattr(args, "calibration_order", None)
    if calibration_seed is None or calibration_order not in {"balanced", "concat"}:
        raise ValueError(
            "--formal_ptq requires an explicit calibration seed and balanced/concat order"
        )
    return {
        "formal_ptq": True,
        "formal_result_path": result_path,
        "formal_eval_batch_size": 1,
        "formal_full_evaluation": True,
        "evaluation_runtime": dict(_EVALUATION_RUNTIME),
    }


def protocol_result_fields(args, recovery_used, ft_used):
    calibration_order = getattr(args, "calibration_order", "balanced")
    calibration_seed = getattr(args, "calibration_seed", 43)
    return {
        "protocol": getattr(args, "protocol", "medsam_ft"),
        "ptq_only": getattr(args, "protocol", "medsam_ft") == "ptq_only",
        "recovery_used": bool(recovery_used),
        "shared_recovery_used": bool(recovery_used),
        "full_finetune_used": bool(ft_used),
        "shared_medsam_ft_used": bool(ft_used),
        "skip_recovery": bool(getattr(args, "skip_recovery", False)),
        "skip_ft": bool(getattr(args, "skip_ft", False)),
        "formal_ptq": bool(getattr(args, "formal_ptq", False)),
        "calibration_seed": calibration_seed,
        "calibration_order": calibration_order,
        "observer_calibration_prefix_policy": (
            "round_robin_across_datasets"
            if calibration_order == "balanced"
            else "concatenated_by_dataset"
        ),
        'evaluation_protocol': {
            'scope': getattr(args, 'eval_scope', 'heldout_20pct'),
            'excluded_calibration_sizes': getattr(
                args, 'eval_exclude_calibration_sizes', None
            ),
            'metric_workers': int(getattr(args, 'eval_metric_workers', 0)),
            'prediction_cache_enabled': bool(getattr(args, 'eval_prediction_dir', None)),
            'prediction_key': getattr(args, 'eval_prediction_key', None),
            'resume_predictions': bool(getattr(args, 'eval_resume_predictions', False)),
            'persistent_workers': bool(getattr(args, 'eval_persistent_workers', True)),
            'prefetch_factor': int(getattr(args, 'eval_prefetch_factor', 2)),
            'non_blocking_transfer': bool(getattr(args, 'eval_non_blocking', True)),
            'empty_cache_per_batch': bool(getattr(args, 'eval_empty_cache', False)),
            'sample_limits_per_dataset': getattr(
                args, 'eval_sample_limits_per_dataset', None
            ),
        },
    }


def adapted_result_label(base_label, ft_used):
    return f"{base_label}+MedSAM-FT" if ft_used else f"{base_label}-ptq-only"
