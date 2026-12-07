#!/usr/bin/env python3
"""Uniform PTQ baseline for MedSAM image encoder.

This script intentionally mirrors pilot_dual/quant_bl_marginal.py for the
fair comparison protocol. The only substantive change is the quantization
policy: every quantized Linear layer in the image encoder uses the same
weight/activation bit-width.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segment_anything import sam_model_registry
from pilot_dual.quant_bl_marginal import (
    build_loaders,
    calibration_fingerprint_matches,
    compute_cal_freq_weights,
    compute_omega_freq,
    eval_all,
    full_finetune_fair,
    load_cached_baseline,
    set_seed,
    split_fingerprint,
    _git_state,
)
from pilot_dual.recovery import recovery_finetune
from pilot_dual.quant_protocol import (
    adapted_result_label,
    add_quant_protocol_args,
    protocol_result_fields,
    resolve_quant_protocol,
    validate_formal_ptq_protocol,
)
from pilot_dual.brevitas_activation_calibration import (
    apply_activation_thresholds,
    collect_activation_thresholds,
    verify_activation_thresholds_frozen,
)
from pilot_dual.brevitas_mse_scale_search import build_image_only_calibration_loader
from pilot_dual.bdmpq_manifests import verify_locked_runtime


def replace_encoder_uniform(model, weight_bit, activation_bit=None):
    """Replace image-encoder Linear layers with uniform W/A QuantLinear."""
    import brevitas.nn as qnn
    import brevitas.quant as quant

    if activation_bit is None:
        activation_bit = weight_bit
    device = next(model.parameters()).device
    bitwidth_map = {}
    for block_id, block in enumerate(model.image_encoder.blocks):
        for module_name, parent in (("qkv", block.attn), ("proj", block.attn)):
            old = getattr(parent, module_name)
            quant_layer = qnn.QuantLinear(
                old.in_features,
                old.out_features,
                bias=old.bias is not None,
                weight_quant=quant.Int8WeightPerTensorFloat,
                input_quant=quant.Int8ActPerTensorFloat,
                weight_bit_width=int(weight_bit),
                input_bit_width=int(activation_bit),
                return_quant_tensor=False,
            ).to(device)
            with torch.no_grad():
                quant_layer.weight.data.copy_(old.weight.data)
                if old.bias is not None:
                    quant_layer.bias.data.copy_(old.bias.data)
            setattr(parent, module_name, quant_layer)

        for module_name in ("lin1", "lin2"):
            old = getattr(block.mlp, module_name)
            quant_layer = qnn.QuantLinear(
                old.in_features,
                old.out_features,
                bias=old.bias is not None,
                weight_quant=quant.Int8WeightPerTensorFloat,
                input_quant=quant.Int8ActPerTensorFloat,
                weight_bit_width=int(weight_bit),
                input_bit_width=int(activation_bit),
                return_quant_tensor=False,
            ).to(device)
            with torch.no_grad():
                quant_layer.weight.data.copy_(old.weight.data)
                if old.bias is not None:
                    quant_layer.bias.data.copy_(old.bias.data)
            setattr(block.mlp, module_name, quant_layer)

        bitwidth_map[block_id] = {"attn": int(weight_bit), "mlp": int(weight_bit)}
        print(
            f"  Block {block_id:2d}: attn=W{int(weight_bit)}A{int(activation_bit)} "
            f"mlp=W{int(weight_bit)}A{int(activation_bit)}"
        )

    return model, bitwidth_map


def compute_uniform_size(bit, num_blocks=12, num_heads=12, mlp_dim=3072):
    params_per_head = 4 * 64 * 768
    params_per_neuron = 2 * 768 + 1
    total_params = (num_blocks * num_heads) * params_per_head + (
        num_blocks * mlp_dim
    ) * params_per_neuron
    total_bits = total_params * float(bit)
    return {
        "avg_bits": float(bit),
        "effective_params_M": float(total_bits / 32.0 / 1e6),
    }


def main():
    parser = argparse.ArgumentParser(description="Uniform PTQ fair baseline")
    parser.add_argument("--medsam_ckpt", default="checkpoints/medsam_vit_b.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", default="results/baseline_uniform_ptq")
    parser.add_argument("--data_roots", nargs="+", default=[
        "data/Kvasir-SEG",
        "data/CVC-ColonDB",
        "data/CVC-ClinicDB",
    ])
    parser.add_argument("--dataset_names", nargs="+", default=["Kvasir", "ColonDB", "ClinicDB"])
    parser.add_argument("--cal_sizes", nargs="+", type=int, default=[64, 38, 26])
    parser.add_argument("--cal_bs", type=int, default=1)
    parser.add_argument("--recovery_bs", type=int, default=1)
    parser.add_argument("--ft_bs", type=int, default=4)
    parser.add_argument("--eval_bs", type=int, default=8)
    parser.add_argument("--nw", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=None)
    parser.add_argument("--train_seed", type=int, default=None)
    parser.add_argument("--calibration_seed", type=int, default=43)
    parser.add_argument("--calibration_order", choices=["balanced", "concat"], default="balanced")
    parser.add_argument("--bit", type=int, required=True, choices=[2, 3, 4, 5, 6, 8],
                        help="Uniform weight bit width.")
    parser.add_argument("--activation_bit", type=int, default=None, choices=[2, 3, 4, 5, 6, 8],
                        help="Uniform activation bit width; defaults to --bit.")
    parser.add_argument(
        "--activation_calibration",
        choices=[
            "none",
            "fp32_percentile",
            "feature_edge_anchored",
            "feature_edge_frozen",
        ],
        default="none",
    )
    parser.add_argument("--activation_calibration_batches", type=int, default=32)
    parser.add_argument("--activation_percentile", type=float, default=99.999)
    parser.add_argument("--activation_stat_aggregation", choices=["mean", "median"], default="mean")
    parser.add_argument(
        "--activation_threshold_source",
        default=None,
        help="Feature-Edge W8A4 results.json supplying frozen selected thresholds.",
    )
    parser.add_argument(
        "--bias_correction",
        choices=["none", "feature_edge_oof_mean"],
        default="none",
    )
    parser.add_argument("--baseline_cache", default=None,
                        help="Optional same-split results.json whose FP32 baseline metrics are reused.")
    parser.add_argument(
        "--locked_manifest_dir",
        default="manifests/locked",
    )
    parser.add_argument("--recovery_steps", "--qat_steps", dest="recovery_steps", type=int, default=100)
    parser.add_argument("--recovery_lr", "--qat_lr", dest="recovery_lr", type=float, default=1e-5)
    parser.add_argument("--feat_distill_weight", type=float, default=0.5)
    parser.add_argument("--boundary_loss_weight", type=float, default=1.0)
    parser.add_argument("--logit_distill_weight", type=float, default=2.0)
    parser.add_argument("--freq_pred_loss_weight", type=float, default=0.5)
    parser.add_argument("--boundary_freq_gamma", "--gamma", dest="boundary_freq_gamma", type=float, default=1.0)
    parser.add_argument("--contour_loss_weight", type=float, default=1.0)
    parser.add_argument("--ft_epochs", type=int, default=20)
    parser.add_argument("--ft_lr", type=float, default=1e-4)
    parser.add_argument("--ft_patience", type=int, default=5)
    add_quant_protocol_args(parser)
    args = parser.parse_args()
    if args.split_seed is None:
        args.split_seed = args.seed
    if args.train_seed is None:
        args.train_seed = args.seed
    recovery_used, ft_used = resolve_quant_protocol(args)
    formal_ptq_validation = validate_formal_ptq_protocol(
        args, recovery_used=recovery_used, ft_used=ft_used
    )
    activation_bit = args.bit if args.activation_bit is None else args.activation_bit
    if args.activation_calibration_batches <= 0:
        raise ValueError("--activation_calibration_batches must be positive")
    if not 0.0 < args.activation_percentile <= 100.0:
        raise ValueError("--activation_percentile must be in (0, 100]")
    if args.activation_calibration in {"feature_edge_anchored", "feature_edge_frozen"}:
        if args.protocol != "ptq_only" or recovery_used or ft_used:
            raise ValueError("Feature-Edge Anchored Clipping requires --protocol ptq_only")
        if activation_bit != 4:
            raise ValueError("Feature-Edge requires fixed A4 deployment")
        if args.activation_calibration == "feature_edge_anchored" and args.bit != 8:
            raise ValueError("The preregistered Feature-Edge ceiling gate requires W8A4")
        if args.activation_calibration == "feature_edge_frozen" and args.bit != 4:
            raise ValueError("The preregistered Feature-Edge transfer requires Uniform W4A4")
        if args.activation_calibration == "feature_edge_frozen" and not args.activation_threshold_source:
            raise ValueError("Frozen Feature-Edge transfer requires --activation_threshold_source")
        if (
            args.split_seed != 42
            or args.calibration_seed != 43
            or args.calibration_order != "balanced"
        ):
            raise ValueError(
                "The preregistered Feature-Edge ceiling gate requires split42, "
                "calibration seed43, and balanced order"
            )
        if args.activation_calibration_batches != 32:
            raise ValueError("The preregistered Feature-Edge ceiling gate requires 32 images")
        if args.dataset_names != ["Kvasir", "ColonDB", "ClinicDB"]:
            raise ValueError("Feature-Edge requires the registered three-domain dataset order")
        registered_roots = [
            "data/Kvasir-SEG",
            "data/CVC-ColonDB",
            "data/CVC-ClinicDB",
        ]
        if [os.path.realpath(path) for path in args.data_roots] != [
            os.path.realpath(path) for path in registered_roots
        ]:
            raise ValueError("Feature-Edge requires the registered dataset roots")
        if args.cal_sizes != [64, 38, 26]:
            raise ValueError("Feature-Edge requires the registered calibration source sizes")
        if not args.baseline_cache:
            raise ValueError(
                "Feature-Edge requires --baseline_cache so held-out data is evaluated exactly once"
            )
    if args.bias_correction != "none" and (
        args.activation_calibration != "feature_edge_frozen"
        or args.bit != 4
        or activation_bit != 4
    ):
        raise ValueError(
            "Uniform bias correction requires W4A4 with frozen Feature-Edge thresholds"
        )

    if args.activation_calibration in {"feature_edge_anchored", "feature_edge_frozen"}:
        from pilot_dual.feature_edge_anchored_clipping import (
            collect_feature_edge_cache,
            run_feature_edge_oof_selection,
        )
    if args.bias_correction != "none":
        from pilot_dual.brevitas_bias_correction import (
            run_feature_edge_bias_correction_oof,
        )

    git_state = _git_state()
    if getattr(args, "formal_ptq", False) and not git_state["tree_clean"]:
        raise RuntimeError(
            "Formal Uniform PTQ requires a clean git worktree: "
            + ", ".join(git_state["status_porcelain"][:20])
        )
    locked_manifest_metadata = None
    if getattr(args, "formal_ptq", False) and args.bit == 3 and activation_bit == 3:
        if args.activation_calibration != "none":
            raise ValueError("Locked Uniform W3A3 requires activation_calibration=none")
        if args.calibration_order != "balanced" or args.cal_sizes != [64, 38, 26]:
            raise ValueError("Locked Uniform W3A3 requires balanced 64/38/26 sources")
        locked_manifest_metadata = verify_locked_runtime(
            args.data_roots,
            args.dataset_names,
            args.split_seed,
            args.calibration_seed,
            args.locked_manifest_dir,
        )

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    set_seed(args.train_seed)

    print("=" * 60)
    print("Uniform PTQ Fair Baseline")
    print(f"  Quantization: W{args.bit}A{activation_bit}, image-encoder Linear layers only")
    print(
        f"  Activation calibration: {args.activation_calibration}, "
        f"batches={args.activation_calibration_batches}, percentile={args.activation_percentile}"
    )
    print(f"  Protocol: {args.protocol}, recovery_used={recovery_used}, full_ft_used={ft_used}")
    print(f"  Recovery: {args.recovery_steps} steps, FT: {args.ft_epochs} epochs")
    print(f"  boundary_freq_gamma={args.boundary_freq_gamma}")
    print(f"  Batch sizes: cal={args.cal_bs} recovery={args.recovery_bs} ft={args.ft_bs} eval={args.eval_bs}")
    print("=" * 60)

    print("\n[1/6] Loading model & data ...")
    model = sam_model_registry["vit_b"](checkpoint=args.medsam_ckpt).to(device).eval()
    _, per_ds_test, combined_cal, combined_cal_loader, train_loader = build_loaders(
        args.data_roots,
        args.dataset_names,
        args.cal_sizes,
        args.cal_bs,
        args.ft_bs,
        args.eval_bs,
        args.recovery_bs,
        args.split_seed,
        args.train_seed,
        args.nw,
        calibration_seed=args.calibration_seed,
        calibration_order=args.calibration_order,
    )
    activation_thresholds = None
    if args.activation_calibration in {"feature_edge_anchored", "feature_edge_frozen"}:
        heldout_samples = sum(len(loader.dataset) for loader in per_ds_test)
        expected_samples = 398 if args.eval_scope == 'heldout_20pct' else 1960
        if heldout_samples != expected_samples:
            raise RuntimeError(
                f'Feature-Edge evaluation count mismatch: {heldout_samples} != {expected_samples}'
            )
        with open(args.baseline_cache, "r", encoding="utf-8") as handle:
            cached_baseline_result = json.load(handle)
        current_split_fingerprint = split_fingerprint(
            args.data_roots,
            args.dataset_names,
            args.cal_sizes,
            args.split_seed,
            calibration_seed=args.calibration_seed,
        )
        if not calibration_fingerprint_matches(
            cached_baseline_result.get("split_fingerprint"), current_split_fingerprint
        ):
            raise ValueError("Feature-Edge baseline cache has a different split fingerprint")
        cached_fp32 = cached_baseline_result.get("baseline")
        cached_fp32_per_dataset = cached_baseline_result.get("baseline_per_dataset")
        required_fp32_metrics = {"mean_dice", "mean_iou", "mean_boundary_f1", "mean_hd95"}
        if not isinstance(cached_fp32, dict) or not required_fp32_metrics.issubset(cached_fp32):
            raise ValueError("Feature-Edge baseline cache must contain explicit FP32 baseline metrics")
        if not isinstance(cached_fp32_per_dataset, dict):
            raise ValueError("Feature-Edge baseline cache must contain FP32 per-dataset metrics")
        if args.activation_calibration == "feature_edge_frozen":
            with open(args.activation_threshold_source, "r", encoding="utf-8") as handle:
                feature_edge_source = json.load(handle)
            source_calibration = feature_edge_source.get("activation_calibration", {})
            source_acceptance = feature_edge_source.get("preregistered_acceptance", {})
            activation_thresholds = source_calibration.get("selected_thresholds")
            if source_calibration.get("method") != "feature_edge_anchored_clipping":
                raise ValueError("Frozen Feature-Edge source has the wrong calibration method")
            if (
                int(feature_edge_source.get("weight_bit", -1)) != 8
                or int(feature_edge_source.get("activation_bit", -1)) != 4
                or feature_edge_source.get("protocol") != "ptq_only"
                or not feature_edge_source.get("ptq_only", False)
                or feature_edge_source.get("recovery_used", True)
                or feature_edge_source.get("full_finetune_used", True)
            ):
                raise ValueError("Frozen Feature-Edge source must be strict W8A4 PTQ-only")
            if not calibration_fingerprint_matches(
                feature_edge_source.get('split_fingerprint'), current_split_fingerprint
            ):
                raise ValueError("Frozen Feature-Edge source has a different split fingerprint")
            source_final = feature_edge_source.get("final", {})
            minimum_gate_recomputed = (
                float(source_final.get("mean_dice", -1.0)) >= 0.895296
                and float(source_final.get("mean_boundary_f1", -1.0)) >= 0.418761
                and float(source_final.get("mean_hd95", float("inf"))) <= 29.3292
            )
            feasibility_gate_recomputed = (
                float(source_final.get("mean_dice", -1.0)) >= 0.905
                and float(source_final.get("mean_boundary_f1", -1.0)) >= 0.430
            )
            if (
                not minimum_gate_recomputed
                or not source_acceptance.get("minimum_effective_gate", {}).get("passed")
            ):
                raise ValueError("Frozen Feature-Edge source did not pass the minimum gate")
            if (
                not feasibility_gate_recomputed
                or not source_acceptance.get("ahc_feasibility_gate", {}).get("passed")
            ):
                raise ValueError("Frozen Feature-Edge source did not pass the AHC feasibility gate")
            if not isinstance(activation_thresholds, dict) or len(activation_thresholds) != 48:
                raise ValueError("Frozen Feature-Edge source must provide 48 selected thresholds")

    feature_edge_cache = None
    feature_edge_calibration_metadata = None
    bias_correction_metadata = {
        "method": "none",
        "label_free": True,
        "gt_mask_accessed": False,
        "bbox_accessed": False,
        "data_budget_images": 0,
        "forward_passes": 0,
        "backward_passes": 0,
    }
    activation_calibration_metadata = {
        "method": "none", "protocol_label": "uncalibrated-A4",
        "label_free": True, "gt_mask_accessed": False,
        "batch_fields_accessed": [], "batches": 0, "samples": 0,
        "forward_passes": 0, "backward_passes": 0,
        "deployment_applied": False,
    }
    if args.activation_calibration == "fp32_percentile":
        activation_thresholds, activation_calibration_metadata = collect_activation_thresholds(
            model,
            combined_cal_loader,
            device,
            max_batches=min(args.activation_calibration_batches, len(combined_cal_loader)),
            percentile=args.activation_percentile,
            aggregation=args.activation_stat_aggregation,
            expected_modules=48,
        )
        activation_calibration_metadata["data_budget_images"] = int(
            activation_calibration_metadata["samples"]
        )
    elif args.activation_calibration == "feature_edge_anchored":
        image_only_loader, feature_edge_calibration_metadata = (
            build_image_only_calibration_loader(
                args.data_roots,
                args.cal_sizes,
                args.split_seed,
                args.calibration_seed,
                args.activation_calibration_batches,
                num_workers=args.nw,
            )
        )
        if len(image_only_loader.dataset) != args.activation_calibration_batches:
            raise RuntimeError("Feature-Edge calibration budget is not exactly 32 images")
        if feature_edge_calibration_metadata["domain_counts"] != [11, 11, 10]:
            raise RuntimeError(
                "Feature-Edge calibration prefix must have domain counts 11/11/10"
            )
        feature_edge_cache = collect_feature_edge_cache(
            model.image_encoder,
            image_only_loader,
            device,
            max_samples=args.activation_calibration_batches,
            expected_modules=48,
        )
        feature_edge_calibration_metadata["case_ids"] = feature_edge_cache["case_ids"]
        activation_calibration_metadata = {
            "method": "feature_edge_anchored_clipping_pending_selection",
            "protocol_label": "feature-edge-anchored-calibrated-A4",
            "label_free": True,
            "gt_mask_accessed": False,
            "batch_fields_accessed": ["image", "case_id", "source_index"],
            "batches": args.activation_calibration_batches,
            "samples": args.activation_calibration_batches,
            "forward_passes": feature_edge_cache["metadata"]["fp32_forward_passes"],
            "backward_passes": 0,
            "deployment_applied": False,
            "image_only_calibration": feature_edge_calibration_metadata,
            "cache": feature_edge_cache["metadata"],
        }
    elif args.activation_calibration == "feature_edge_frozen":
        activation_calibration_metadata = {
            "method": "feature_edge_anchored_clipping_frozen_transfer",
            "protocol_label": "feature-edge-anchored-frozen-A4",
            "label_free": True,
            "gt_mask_accessed": False,
            "batch_fields_accessed": [],
            "batches": 0,
            "samples": 0,
            "forward_passes": 0,
            "backward_passes": 0,
            "deployment_applied": False,
            "threshold_source": os.path.abspath(args.activation_threshold_source),
            "source_selected": source_calibration.get("selected"),
            "source_thresholds": activation_thresholds,
        }
        if args.bias_correction == "feature_edge_oof_mean":
            image_only_loader, feature_edge_calibration_metadata = (
                build_image_only_calibration_loader(
                    args.data_roots,
                    args.cal_sizes,
                    args.split_seed,
                    args.calibration_seed,
                    args.activation_calibration_batches,
                    num_workers=args.nw,
                )
            )
            if feature_edge_calibration_metadata["domain_counts"] != [11, 11, 10]:
                raise RuntimeError("Uniform bias correction requires domain counts 11/11/10")
            feature_edge_cache = collect_feature_edge_cache(
                model.image_encoder,
                image_only_loader,
                device,
                max_samples=args.activation_calibration_batches,
                expected_modules=48,
            )
            feature_edge_calibration_metadata["case_ids"] = feature_edge_cache["case_ids"]
    if args.activation_calibration == "fp32_percentile":
        activation_calibration_metadata["protocol_label"] = (
            f"fp32-percentile-calibrated-A{activation_bit}"
        )
    elif args.activation_calibration == "none":
        activation_calibration_metadata["protocol_label"] = f"uncalibrated-A{activation_bit}"

    print("\n[2/6] FP32 baseline evaluation ...")
    if args.activation_calibration in {"feature_edge_anchored", "feature_edge_frozen"}:
        baseline_all = {
            "macro": cached_fp32,
            "per_dataset": cached_fp32_per_dataset,
        }
        print(f"  Loaded validated FP32 baseline: {args.baseline_cache}")
    elif args.baseline_cache:
        baseline_all = load_cached_baseline(args.baseline_cache)
        print(f"  Loaded cached baseline: {args.baseline_cache}")
    else:
        baseline_all = eval_all(
            model, per_ds_test, args.dataset_names, device, evaluation_id="baseline"
        )
    baseline = baseline_all["macro"]
    print(
        f"  FP32: Dice={baseline['mean_dice']:.4f} "
        f"BF1={baseline['mean_boundary_f1']:.4f} HD95={baseline['mean_hd95']:.1f}"
    )

    print(f"\n[3/6] Replacing encoder with uniform W{args.bit}A{activation_bit} QuantLinear ...")
    model, bitwidth_map = replace_encoder_uniform(model, args.bit, activation_bit)
    if args.activation_calibration == "feature_edge_anchored":
        activation_thresholds, activation_calibration_metadata = (
            run_feature_edge_oof_selection(
                model.image_encoder,
                feature_edge_cache,
                feature_edge_calibration_metadata["records"],
                device,
                expected_modules=48,
            )
        )
        activation_calibration_metadata["image_only_calibration"] = (
            feature_edge_calibration_metadata
        )
        activation_calibration_metadata["data_budget_images"] = int(
            len(feature_edge_cache["images"])
        )
        del feature_edge_cache, image_only_loader
        feature_edge_cache = None
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.empty_cache()
    elif activation_thresholds is not None:
        deployment_metadata = apply_activation_thresholds(
            model, activation_thresholds, expected_modules=48
        )
        activation_calibration_metadata["deployment_applied"] = True
        activation_calibration_metadata["deployment"] = deployment_metadata
        if args.bias_correction == "feature_edge_oof_mean":
            bias_correction_metadata = run_feature_edge_bias_correction_oof(
                model.image_encoder,
                feature_edge_cache,
                feature_edge_calibration_metadata["records"],
                activation_thresholds,
                device,
                expected_modules=48,
            )
            bias_correction_metadata["forward_passes"] = int(
                bias_correction_metadata["correction_estimation_forward_passes"]
                + bias_correction_metadata["candidate_scoring_forward_passes"]
            )
            del feature_edge_cache, image_only_loader
            feature_edge_cache = None
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.empty_cache()
    size_info = compute_uniform_size(args.bit)
    print(
        f"  avg_bits={size_info['avg_bits']:.2f}, "
        f"effective_params={size_info['effective_params_M']:.2f}M"
    )

    if recovery_used:
        print(f"\n[4/6] QAT recovery ({args.recovery_steps} steps, v8.5 loss) ...")
        freq_weights = compute_cal_freq_weights(combined_cal)
        omega_freq = compute_omega_freq(combined_cal) if args.boundary_freq_gamma > 0 else None
        feature_teacher = sam_model_registry["vit_b"](checkpoint=args.medsam_ckpt).cpu().eval()
        for p in feature_teacher.parameters():
            p.requires_grad_(False)
        recovery_finetune(
            model,
            combined_cal_loader,
            device,
            n_steps=args.recovery_steps,
            lr=args.recovery_lr,
            feature_teacher=feature_teacher,
            feat_distill_weight=args.feat_distill_weight,
            boundary_loss_weight=args.boundary_loss_weight,
            logit_distill_weight=args.logit_distill_weight,
            freq_pred_loss_weight=args.freq_pred_loss_weight,
            freq_weights=freq_weights,
            boundary_freq_gamma=args.boundary_freq_gamma,
            contour_loss_weight=args.contour_loss_weight,
            omega_freq=omega_freq,
        )
        del feature_teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("\n[4/6] QAT recovery skipped by protocol.")

    ft_info = None
    if ft_used:
        print(f"\n[5/6] Full fine-tuning ({args.ft_epochs} epochs) ...")
        ft_result = full_finetune_fair(
            model,
            train_loader,
            per_ds_test,
            args.dataset_names,
            device,
            args.ft_epochs,
            args.ft_lr,
            args.ft_patience,
        )
        if isinstance(ft_result, tuple):
            model, ft_info = ft_result
        else:
            model = ft_result
    else:
        print("\n[5/6] Full fine-tuning skipped by protocol.")

    print("\n[6/6] Final evaluation ...")
    final_all = eval_all(
        model, per_ds_test, args.dataset_names, device, evaluation_id="final"
    )
    final = final_all["macro"]
    if activation_thresholds is not None:
        activation_calibration_metadata["post_eval_freeze_check"] = (
            verify_activation_thresholds_frozen(
                model, activation_thresholds, expected_modules=48
            )
        )

    method_name = f"Uniform PTQ W{args.bit}A{activation_bit}"
    if args.activation_calibration == "feature_edge_anchored":
        method_name += " + Feature-Edge Anchored Clipping"
    elif args.activation_calibration == "feature_edge_frozen":
        method_name += " + Frozen Feature-Edge A4"
    if args.bias_correction == "feature_edge_oof_mean":
        method_name += " + OOF Bias Correction"
    results = {
        "commit_sha": git_state["commit_sha"],
        "archived_source_commit": git_state["archived_source_commit"],
        "git_tree_clean_at_start": git_state["tree_clean"],
        "method": method_name,
        "quantization_policy": "uniform",
        "quantized_modules": "image_encoder.blocks.*.{attn.qkv,attn.proj,mlp.lin1,mlp.lin2}",
        "bit": args.bit,
        "weight_bit": args.bit,
        "activation_bit": activation_bit,
        "activation_calibration": activation_calibration_metadata,
        "bias_correction": bias_correction_metadata,
        "activation_protocol_label": activation_calibration_metadata["protocol_label"],
        "wa_policy": "uniform-W/fixed-A" if activation_bit != args.bit else "uniform-WA",
        "baseline_cache": args.baseline_cache,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "train_seed": args.train_seed,
        "calibration_seed": args.calibration_seed,
        "calibration_order": args.calibration_order,
        "locked_manifests": locked_manifest_metadata,
        "calibration_manifest_sha256": (
            locked_manifest_metadata["calibration_manifest_sha256"]
            if locked_manifest_metadata is not None else None
        ),
        "evaluation_manifest_sha256": (
            locked_manifest_metadata["evaluation_manifest_sha256"]
            if locked_manifest_metadata is not None else None
        ),
        "calibration_domain_counts": (
            locked_manifest_metadata["calibration_domain_counts"]
            if locked_manifest_metadata is not None else None
        ),
        "split_fingerprint": split_fingerprint(
            args.data_roots, args.dataset_names, args.cal_sizes, args.split_seed,
            calibration_seed=args.calibration_seed),
        "deterministic": {
            "torch_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "torch_cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "train_loader_generator_seed": args.train_seed + 100003,
        },
        "avg_bits": size_info["avg_bits"],
        "effective_params_M": size_info["effective_params_M"],
        "cal_sizes": args.cal_sizes,
        "recovery_steps": args.recovery_steps,
        "recovery_lr": args.recovery_lr,
        "ft_epochs": args.ft_epochs,
        "ft_lr": args.ft_lr,
        "ft_patience": args.ft_patience,
        "select_best_by": (ft_info or {}).get("select_best_by", "val_loss"),
        "ft_selection": ft_info,
        "boundary_freq_gamma": args.boundary_freq_gamma,
        "contour_loss_weight": args.contour_loss_weight,
        "batch_sizes": {
            "cal": args.cal_bs,
            "recovery": args.recovery_bs,
            "full_finetune": args.ft_bs,
            "eval": args.eval_bs,
        },
        "baseline": baseline,
        "baseline_per_dataset": baseline_all["per_dataset"],
        "baseline_per_case": baseline_all.get("per_case"),
        "final": final,
        "final_per_dataset": final_all["per_dataset"],
        "final_per_case": final_all["per_case"],
        "final_evaluation_runtime": final_all.get("evaluation_runtime"),
        "evaluation_manifests": final_all.get("evaluation_manifests"),
        "bitwidth_map": bitwidth_map,
        "formal_ptq_validation": formal_ptq_validation,
    }
    if args.activation_calibration == "feature_edge_anchored":
        minimum_gate = {
            "dice_threshold": 0.895296,
            "boundary_f1_threshold": 0.418761,
            "hd95_threshold": 29.3292,
            "dice_pass": float(final["mean_dice"]) >= 0.895296,
            "boundary_f1_pass": float(final["mean_boundary_f1"]) >= 0.418761,
            "hd95_pass": float(final["mean_hd95"]) <= 29.3292,
        }
        minimum_gate["passed"] = all(
            minimum_gate[key]
            for key in ("dice_pass", "boundary_f1_pass", "hd95_pass")
        )
        ahc_feasibility_gate = {
            "dice_threshold": 0.905,
            "boundary_f1_threshold": 0.430,
            "dice_pass": float(final["mean_dice"]) >= 0.905,
            "boundary_f1_pass": float(final["mean_boundary_f1"]) >= 0.430,
        }
        ahc_feasibility_gate["passed"] = all(
            ahc_feasibility_gate[key]
            for key in ("dice_pass", "boundary_f1_pass")
        )
        results["preregistered_acceptance"] = {
            "reference_default_w8a4": {
                "mean_dice": 0.892296,
                "mean_boundary_f1": 0.418761,
                "mean_hd95": 28.3292,
            },
            "minimum_effective_gate": minimum_gate,
            "ahc_feasibility_gate": ahc_feasibility_gate,
            "decision": (
                "advance_to_uniform_w4a4"
                if minimum_gate["passed"] and ahc_feasibility_gate["passed"]
                else "retain_as_activation_ablation_only"
                if minimum_gate["passed"]
                else "stop_feature_edge_branch"
            ),
        }
    elif args.activation_calibration == "feature_edge_frozen":
        if args.bias_correction == "feature_edge_oof_mean":
            reference = {
                "mean_dice": 0.864014,
                "mean_boundary_f1": 0.288934,
                "mean_hd95": 33.0123,
            }
            deltas = {
                "dice": float(final["mean_dice"]) - reference["mean_dice"],
                "boundary_f1": float(final["mean_boundary_f1"]) - reference["mean_boundary_f1"],
                "hd95": float(final["mean_hd95"]) - reference["mean_hd95"],
            }
            results["preregistered_acceptance"] = {
                "reference_uniform_w4a4_frozen_feature_edge": reference,
                "deltas": deltas,
                "decision": "uniform_bias_correction_ablation_complete",
            }
        else:
            uniform_w4_gate = {
            "dice_threshold": 0.859022,
            "boundary_f1_threshold": 0.262763,
            "hd95_threshold": 37.1251,
            "dice_pass": float(final["mean_dice"]) >= 0.859022,
            "boundary_f1_pass": float(final["mean_boundary_f1"]) >= 0.262763,
            "hd95_pass": float(final["mean_hd95"]) <= 37.1251,
            }
            uniform_w4_gate["passed"] = all(
                uniform_w4_gate[key]
                for key in ("dice_pass", "boundary_f1_pass", "hd95_pass")
            )
            results["preregistered_acceptance"] = {
                "reference_default_w4a4": {
                    "mean_dice": 0.854022,
                    "mean_boundary_f1": 0.262763,
                    "mean_hd95": 36.1251,
                },
                "uniform_w4_transfer_gate": uniform_w4_gate,
                "decision": (
                    "advance_to_frozen_avgw4_map"
                    if uniform_w4_gate["passed"]
                    else "stop_before_mixed_map"
                ),
            }
    results.update(protocol_result_fields(args, recovery_used, ft_used))
    try:
        try:
            from pilot_dual.baseline_metadata import get_baseline_result_metadata
        except Exception:
            from baseline_metadata import get_baseline_result_metadata
        results.update(get_baseline_result_metadata(
            "uniform_ptq",
            official_or_adapted="uniform-sanity",
            shared_medsam_ft_used=ft_used,
            result_label=adapted_result_label("uniform-sanity", ft_used),
        ))
    except Exception as exc:
        results["baseline_metadata_error"] = str(exc)

    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"  Method: Uniform PTQ W{args.bit}A{activation_bit}")
    print(f"  Params: {size_info['effective_params_M']:.2f}M")
    print(f"  Dice:   {final['mean_dice']:.4f}")
    print(f"  BF1:    {final['mean_boundary_f1']:.4f}")
    print(f"  IoU:    {final['mean_iou']:.4f}")
    print(f"  HD95:   {final['mean_hd95']:.1f}")


if __name__ == "__main__":
    main()
