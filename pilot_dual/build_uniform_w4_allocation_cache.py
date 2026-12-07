#!/usr/bin/env python3
"""Build an all-W4 control cache from a validated fair allocation manifest."""

import argparse
import hashlib
import json
from pathlib import Path


UNIFORM_ALL_W4_CONTROL = "uniform_all_w4"


def is_uniform_w4_control(payload):
    override = payload.get("allocation_override", {})
    if override.get("control") != UNIFORM_ALL_W4_CONTROL:
        return False
    bitwidth_map = payload.get("bitwidth_map", {})
    if set(bitwidth_map) != {str(index) for index in range(12)}:
        raise ValueError("Uniform W4 control must contain exactly 12 block entries")
    if any(row != {"attn": 4, "mlp": 4} for row in bitwidth_map.values()):
        raise ValueError("Uniform W4 control marker requires an all-W4 bit map")
    return True


def apply_uniform_w4_result_metadata(results, cache_payload):
    """Describe the operations actually executed by the all-W4 control run."""
    if not is_uniform_w4_control(cache_payload):
        return results

    output_probe = dict(results.get("output_probe", {}))
    output_probe.update({
        "executed": False,
        "label_free": True,
        "segmentation_mask_accessed": False,
        "gt_bbox_accessed": False,
        "prompt_source": None,
        "boundary_source": None,
        "boundary_weight": None,
        "mask_weight": None,
        "threshold": None,
        "reference_bit": None,
        "aggregation": None,
        "aggregation_groups": None,
        "crossfit_selection": None,
        "trim_q": None,
        "tail_boundary_weight": None,
        "tail_boundary_quantile": None,
        "probe_backend": None,
    })
    revision = dict(results.get("revision_alignment", {}))
    revision.update({
        "eq5_boundary_leverage_fisher": False,
        "dice_bce_decoupled_for_main_path": False,
        "label_free_boundary_leverage": False,
        "mask_free_gt_box_prompted_boundary_leverage": False,
        "historical_weighted_loss_bl": False,
        "eq7_constrained_allocation": False,
    })
    results.update({
        "method": "Uniform W4 + Feature-Edge + OOF bias correction",
        "fisher_mode": "none",
        "importance_objective": "uniform_all_w4_no_bit_selection",
        "importance_uses_gt_mask": False,
        "importance_uses_gt_bbox": False,
        "importance_uses_dice_bce_loss": False,
        "main_table_label_free_ptq": results.get("protocol") == "ptq_only",
        "main_table_mask_free_ptq": results.get("protocol") == "ptq_only",
        "allocation_mode": "uniform_fixed",
        "allocation_solver": "none",
        "enforce_cost_monotonicity": False,
        "cost_tables": None,
        "loss_probe_batches": None,
        "local_recon_batches": None,
        "output_probe": output_probe,
        "revision_alignment": revision,
        "allocation_control": dict(cache_payload["allocation_override"]),
    })
    return results


def build_uniform_w4_cache(payload, source_path, source_sha256):
    required = {
        "allocation_unit": "block",
        "allocation_mode": "true_marginal",
        "allocation_solver": "dp",
        "fisher_mode": "bl_output_probe",
        "fixed_activation_bit": 4,
        "calibration_order": "balanced",
        "loss_probe_batches": 32,
    }
    for key, expected in required.items():
        if payload.get(key) != expected:
            raise ValueError(f"Source {key}={payload.get(key)!r}, expected {expected!r}")
    if payload.get("bit_options") != [2, 3, 4, 5, 6, 7, 8]:
        raise ValueError("Source does not use the registered wide bit options")
    if payload.get("output_probe", {}).get("aggregation") != "mean":
        raise ValueError("Source does not use mean output-probe aggregation")

    result = {
        "method": "Uniform W4 allocation control manifest",
        "target_avg_bits": 4.0,
        "avg_bits": 4.0,
        "allocation_unit": "block",
        "allocation_mode": "true_marginal",
        "allocation_solver": "dp",
        "fisher_mode": "bl_output_probe",
        "fixed_activation_bit": 4,
        "split_seed": payload.get("split_seed"),
        "calibration_seed": payload.get("calibration_seed"),
        "calibration_order": "balanced",
        "split_fingerprint": payload.get("split_fingerprint"),
        "protected_blocks": [],
        "loss_probe_batches": 32,
        "bit_options": [2, 3, 4, 5, 6, 7, 8],
        "output_probe": {"aggregation": "mean", "crossfit_selection": None},
        "bitwidth_map": {
            str(index): {"attn": 4, "mlp": 4} for index in range(12)
        },
    }
    result["allocation_override"] = {
        "control": UNIFORM_ALL_W4_CONTROL,
        "source_path": str(source_path),
        "source_sha256": str(source_sha256),
        "source_fields_copied": [
            "split_seed",
            "calibration_seed",
            "split_fingerprint",
        ],
        "source_was_gt_box_assisted": bool(payload.get("importance_uses_gt_bbox")),
        "source_cost_tables_copied": False,
        "source_bit_map_copied": False,
        "deployed_map_depends_on_source_costs_or_map": False,
        "deployed_map_construction": "constant_all_w4",
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()

    source = Path(args.source)
    source_bytes = source.read_bytes()
    payload = json.loads(source_bytes.decode("utf-8"))
    result = build_uniform_w4_cache(
        payload,
        source.resolve(),
        hashlib.sha256(source_bytes).hexdigest(),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
