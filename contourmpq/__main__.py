"""Command line entry point for the matched ContourMPQ experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

from .protocol import (
    ASSET_ROOT,
    CHECKPOINT_SHA256,
    DOMAINS,
    LOCKED,
    METHODS,
    PUBLICATION_COHORT,
    ROOT,
    SEEDS,
    cohort_entries,
    data_roots,
)


MPQ_FLAGS = (
    "--target_avg_bits", "3.0",
    "--bit_options", "2", "3", "4", "5", "6", "7", "8",
    "--fixed_activation_bit", "3",
    "--activation_calibration", "none",
    "--probe_activation_policy", "deployment",
    "--loss_probe_batches", "32",
    "--output_probe_aggregation", "mean",
    "--allocation_mode", "true_marginal",
    "--allocation_unit", "block",
    "--allocation_solver", "dp",
    "--enforce_cost_monotonicity",
    "--cost_weight_quant_granularity", "per_tensor",
    "--skip_baseline_eval",
)
METHOD_FLAGS = {
    "contourmpq": (
        "--fisher_mode", "boundary_only_probe",
        "--boundary_source", "pseudo", "--boundary_band_radius", "2",
    ),
    "global-mse": ("--fisher_mode", "output_mse_probe"),
    "inverse-slope": (
        "--fisher_mode", "bl_displacement_probe",
        "--boundary_source", "pseudo", "--boundary_band_radius", "2",
        "--slope_floor_quantile", "0.05", "--slope_operator", "sobel",
        "--slope_min", "1e-6", "--empty_boundary_fallback", "boundary_only",
    ),
    "weighted-boundary": (
        "--fisher_mode", "bl_output_probe", "--output_probe_boundary_weight", "4.0",
        "--output_probe_mask_weight", "0.25", "--output_probe_threshold", "0.5",
    ),
    "uniform": ("--bit", "3", "--activation_bit", "3", "--activation_calibration", "none"),
}
PREDICTION_KEY = "model"


def absolute_path(raw):
    return Path(raw).expanduser().resolve()


def cuda_device(raw):
    if re.fullmatch(r"cuda:\d+", raw) is None:
        raise argparse.ArgumentTypeError("Use an explicit visible GPU index, e.g. cuda:0")
    return raw


def run_command(args):
    # Algorithm 1 inputs. ISIC and Polyp change only the input pool and
    # split here. The MPQ solver, probe budget and deployment bits stay fixed.
    isic = args.dataset == "isic"
    if isic and args.seed not in (43, 44, 45):
        raise ValueError("Table 3 ISIC uses calibration seeds 43, 44 and 45.")
    roots = [args.data_root] if isic else data_roots(args.data_root)
    domains = ["ISIC2018"] if isic else DOMAINS
    sizes = ["32"] if isic else ["64", "38", "26"]
    excluded = ["32"] if isic else ["11", "11", "10"]
    manifests = args.output / "splits" if isic else LOCKED
    method_flags = list(METHOD_FLAGS[args.method])
    if args.radius is not None:
        if isic or args.method != "contourmpq" or args.seed not in (43, 44, 45):
            raise ValueError("Table S3 needs Polyp ContourMPQ and a seed in 43..45.")
        method_flags[method_flags.index("--boundary_band_radius") + 1] = str(args.radius)
        method_flags.append("--boundary_radius_sensitivity")
    uniform = args.method == "uniform"
    if isic and not uniform:
        method_flags.extend(["--pi_r", "1"])
    entry = "baseline_uniform_ptq.py" if uniform else "quant_bl_marginal.py"
    flags = () if uniform else MPQ_FLAGS
    return [
        sys.executable, "-u", str(ROOT / "pilot_dual" / entry),
        "--device", args.device,
        "--medsam_ckpt", str(args.checkpoint),
        "--data_roots", *map(str, roots),
        "--dataset_names", *domains,
        "--cal_sizes", *sizes,
        "--cal_bs", "1", "--recovery_bs", "1", "--ft_bs", "4", "--eval_bs", "1", "--nw", "2",
        "--seed", "42", "--split_seed", "42", "--train_seed", "42",
        "--calibration_seed", str(args.seed), "--calibration_order", "balanced",
        "--protocol", "ptq_only", "--formal_ptq", "--recovery_steps", "0", "--ft_epochs", "0",
        "--locked_manifest_dir", str(manifests),
        *flags, *method_flags,
        "--eval_scope", "all_non_calibration", "--eval_exclude_calibration_sizes", *excluded,
        "--eval_metric_workers", "2", "--eval_max_pending_metrics", "4",
        "--eval_prediction_dir", str(args.output / "predictions"),
        "--eval_prediction_key", PREDICTION_KEY,
        "--output_dir", str(args.output / "results"),
    ]


def validate_data(data_root):
    from pilot_phase1.dataset import PolypDataset

    entries = cohort_entries("population")
    for name, root in zip(DOMAINS, data_roots(data_root)):
        dataset = PolypDataset(root, bbox_shift=0)
        expected = [row["case_id"] for row in entries if row["dataset"] == name]
        if dataset.img_files != expected:
            raise ValueError(f"{root}/images does not match the locked {name} case list.")
        if [Path(name).stem for name in dataset.img_files] != [
            Path(name).stem for name in dataset.mask_files
        ]:
            raise ValueError(f"{root}/masks needs one mask with the same stem as each image.")


def run(args):
    command = run_command(args)
    if args.dry_run:
        print(shlex.join(command))
        return 0

    from contourmpq.provenance import source_state
    import torch

    if int(args.device.split(":")[1]) >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.device} is unavailable.")
    state = source_state()
    if not state["tree_clean"]:
        raise ValueError("The matched protocol needs an intact release or a clean Git worktree.")
    if args.output.exists():
        raise ValueError(f"Choose a new output directory. Already exists: {args.output}")
    with args.checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if checkpoint_sha256 != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 does not match the paper's MedSAM ViT-B weights.")
    if args.dataset == "isic":
        from .isic import prepare
        prepare(args.data_root, args.output / "splits")
    else:
        validate_data(args.data_root)
        args.output.mkdir(parents=True)
    metadata = {
        "method": args.method, "seed": args.seed, "prediction_key": PREDICTION_KEY,
        "dataset": args.dataset, "sensitivity_radius": args.radius,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def score(args):
    from .scoring import score_run

    score_run(args.run_dir, args.data_root, args.cohort, args.fp32, args.output)
    return 0


def summarize(args):
    from .analysis import summarize_holdout

    summarize_holdout(args.scores_dir, args.output)
    return 0


def paper(args):
    from .paper import replay_paper

    replay_paper(args.stats_dir, args.output, tex_only=args.tex_only)
    return 0


def prepare_isic(args):
    from .isic import prepare

    print(json.dumps(prepare(args.data_root, args.output), indent=2))
    return 0


def study(args):
    from .studies import summarize_study

    try:
        summarize_study(args.study, args.runs, args.output)
    except KeyError as error:
        raise ValueError(f"Missing study input field: {error}") from error
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproduce the ContourMPQ experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    isic = commands.add_parser("prepare-isic", help="Verify ISIC 2018 inputs and rebuild Table 3 splits.")
    isic.add_argument("--data-root", type=absolute_path, required=True, help="Folder with images/ and masks/.")
    isic.add_argument("--output", type=absolute_path, required=True, help="New directory for six manifests.")
    isic.set_defaults(action=prepare_isic)

    runner = commands.add_parser("run", help="Run one method for one calibration draw on CUDA.")
    runner.add_argument("--dataset", choices=("polyp", "isic"), default="polyp")
    runner.add_argument("--radius", type=int, choices=(1, 2, 3, 4),
                        help="Opt into Table S3 on Polyp, separate from the main study.")
    runner.add_argument("--method", choices=METHODS, required=True)
    runner.add_argument("--seed", choices=SEEDS, type=int, required=True, metavar="43..54")
    runner.add_argument("--data-root", type=absolute_path, required=True)
    runner.add_argument("--checkpoint", type=absolute_path, required=True)
    runner.add_argument("--device", type=cuda_device, required=True)
    runner.add_argument("--output", type=absolute_path, required=True)
    runner.add_argument("--dry-run", action="store_true", help="Print the archived runner command.")
    runner.set_defaults(action=run)

    extra = commands.add_parser("study", help="Aggregate full-pool per-case results with Band F1.")
    extra.add_argument("study", choices=("isic", "radius", "context"))
    extra.add_argument("--runs", type=absolute_path, required=True)
    extra.add_argument("--output", type=absolute_path, required=True)
    extra.set_defaults(action=study)

    scorer = commands.add_parser("score", help="Score saved masks with the paper's surface metrics.")
    scorer.add_argument("--run-dir", type=absolute_path, required=True)
    scorer.add_argument("--data-root", type=absolute_path, required=True)
    scorer.add_argument("--cohort", choices=(PUBLICATION_COHORT, "full1960"), default=PUBLICATION_COHORT)
    scorer.add_argument("--fp32", action="store_true", help="Score a Uniform run's FP32 reference.")
    scorer.add_argument("--output", type=absolute_path, required=True)
    scorer.set_defaults(action=score)

    summary = commands.add_parser("summarize", help="Summarize 1,249-case scores and paired intervals.")
    summary.add_argument("--scores-dir", type=absolute_path, required=True)
    summary.add_argument("--output", type=absolute_path, required=True)
    summary.set_defaults(action=summarize)

    replay = commands.add_parser("paper", help="Render the matched Polyp paper figures and tables.")
    replay.add_argument("--stats-dir", type=absolute_path, default=ASSET_ROOT / "reference")
    replay.add_argument("--output", type=absolute_path, required=True)
    replay.add_argument("--tex-only", action="store_true", help="Write PGFPlots inputs and LaTeX tables.")
    replay.set_defaults(action=paper)

    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
