#!/usr/bin/env python3
"""Image-only MSE search for Brevitas activation scales on a fixed bit map."""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from skimage import io, transform as sk_transform
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segment_anything import sam_model_registry

from pilot_dual.brevitas_activation_calibration import (
    apply_activation_thresholds,
    encoder_linear_modules,
    verify_activation_thresholds_frozen,
)
from pilot_dual.quant_bl_marginal import (
    _round_robin_concat_indices,
    _select_calibration_indices,
    build_loaders,
    eval_all,
    replace_encoder,
    set_seed,
    split_fingerprint,
)
from pilot_phase1.dataset import _sort_key


ATTENTION_SUFFIXES = ("attn.qkv", "attn.proj")
MLP_SUFFIXES = ("mlp.lin1", "mlp.lin2")


class ImageOnlyPolypDataset(Dataset):
    """MedSAM image preprocessing without listing or reading a mask directory."""

    def __init__(self, data_root, image_size=1024):
        self.data_root = data_root
        self.image_size = int(image_size)
        self.img_dir = os.path.join(data_root, "images")
        image_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        self.img_files = sorted(
            [
                filename
                for filename in os.listdir(self.img_dir)
                if filename.lower().endswith(image_extensions)
            ],
            key=_sort_key,
        )

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, index):
        filename = self.img_files[int(index)]
        image = io.imread(os.path.join(self.img_dir, filename))
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]
        image = sk_transform.resize(
            image,
            (self.image_size, self.image_size),
            order=3,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float64)
        image = (image - image.min()) / np.clip(
            image.max() - image.min(), a_min=1e-8, a_max=None
        )
        return {
            "image": torch.tensor(image).float().permute(2, 0, 1),
            "case_id": filename,
            "source_index": int(index),
        }


def calibration_index_plan(
    dataset_lengths,
    cal_sizes,
    split_seed,
    calibration_seed,
    max_samples,
):
    """Reproduce the existing split and balanced calibration prefix by index."""
    if len(dataset_lengths) != len(cal_sizes):
        raise ValueError("dataset_lengths and cal_sizes must align")
    selected = []
    for dataset_index, (length, cal_size) in enumerate(
        zip(dataset_lengths, cal_sizes)
    ):
        generator = torch.Generator().manual_seed(int(split_seed))
        order = torch.randperm(int(length), generator=generator).tolist()
        train_size = max(1, int(round(int(length) * 0.8)))
        selected.append(
            _select_calibration_indices(
                order[:train_size],
                int(cal_size),
                calibration_seed=int(calibration_seed),
                dataset_index=dataset_index,
            )
        )
    balanced = _round_robin_concat_indices([len(indices) for indices in selected])
    used = balanced[: min(int(max_samples), len(balanced))]
    offsets = np.cumsum([0] + [len(indices) for indices in selected[:-1]]).tolist()
    counts = [0 for _ in selected]
    records = []
    for combined_index in used:
        domain_index = max(
            index for index, offset in enumerate(offsets) if offset <= combined_index
        )
        local_index = combined_index - offsets[domain_index]
        source_index = selected[domain_index][local_index]
        counts[domain_index] += 1
        records.append(
            {
                "domain_index": int(domain_index),
                "source_index": int(source_index),
            }
        )
    return selected, used, counts, records


def build_image_only_calibration_loader(
    roots,
    cal_sizes,
    split_seed,
    calibration_seed,
    max_samples,
    num_workers=0,
):
    datasets = [ImageOnlyPolypDataset(root) for root in roots]
    selected, balanced_indices, counts, records = calibration_index_plan(
        [len(dataset) for dataset in datasets],
        cal_sizes,
        split_seed,
        calibration_seed,
        max_samples,
    )
    subsets = [
        Subset(dataset, indices) for dataset, indices in zip(datasets, selected)
    ]
    balanced_dataset = Subset(ConcatDataset(subsets), balanced_indices)

    def seed_worker(worker_id):
        worker_seed = int(calibration_seed) + 1009 * (worker_id + 1)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    loader = DataLoader(
        balanced_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    metadata = {
        "samples": len(balanced_dataset),
        "domain_counts": [int(value) for value in counts],
        "records": records,
        "batch_fields": ["image", "case_id", "source_index"],
        "mask_directory_listed": False,
        "mask_file_read": False,
        "bbox_constructed": False,
    }
    return loader, metadata


def _input_scale_value(module):
    try:
        scaling_impl = (
            module.input_quant.fused_activation_quant_proxy.tensor_quant.scaling_impl
        )
        value = scaling_impl.value
    except AttributeError as exc:
        raise ValueError(
            f"Module {type(module).__name__} has no supported input scale"
        ) from exc
    if not torch.is_tensor(value) or value.numel() != 1:
        raise ValueError("Expected a scalar Brevitas per-tensor input scale")
    return float(value.detach().item())


def snapshot_activation_thresholds(model_or_encoder, expected_modules=48):
    modules = encoder_linear_modules(model_or_encoder)
    if expected_modules is not None and len(modules) != int(expected_modules):
        raise ValueError(
            f"Expected {expected_modules} QuantLinear modules, found {len(modules)}"
        )
    values = {name: _input_scale_value(module) for name, module in modules.items()}
    invalid = [
        name for name, value in values.items() if not math.isfinite(value) or value <= 0
    ]
    if invalid:
        raise RuntimeError(f"Invalid activation scales: {invalid[:5]}")
    return values


def scaled_activation_thresholds(anchor, attention_multiplier, mlp_multiplier):
    attention_multiplier = float(attention_multiplier)
    mlp_multiplier = float(mlp_multiplier)
    if attention_multiplier <= 0.0 or mlp_multiplier <= 0.0:
        raise ValueError("Activation-scale multipliers must be positive")
    scaled = {}
    for name, value in anchor.items():
        if name.endswith(ATTENTION_SUFFIXES):
            multiplier = attention_multiplier
        elif name.endswith(MLP_SUFFIXES):
            multiplier = mlp_multiplier
        else:
            raise ValueError(f"Unclassified encoder Linear module: {name}")
        scaled[name] = float(value) * multiplier
    return scaled


def choose_mse_candidate(rows):
    if not rows:
        raise ValueError("No MSE candidates were evaluated")
    return min(
        rows,
        key=lambda row: (
            float(row["normalized_mse"]),
            abs(float(row["attention_multiplier"]) - 1.0)
            + abs(float(row["mlp_multiplier"]) - 1.0),
            float(row["attention_multiplier"]),
            float(row["mlp_multiplier"]),
        ),
    )


def normalized_embedding_mse(quantized, reference, epsilon=1e-12):
    quantized = quantized.float()
    reference = reference.float()
    numerator = (quantized - reference).square().sum()
    denominator = reference.square().sum().clamp_min(float(epsilon))
    return numerator / denominator


def quantlinear_weight_digest(model_or_encoder):
    digest = hashlib.sha256()
    modules = encoder_linear_modules(model_or_encoder)
    for name, module in modules.items():
        digest.update(name.encode("utf-8"))
        digest.update(module.weight.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_source_result(source):
    errors = []
    if source.get("allocation_unit") != "block":
        errors.append("allocation_unit must be block")
    if int(source.get("fixed_activation_bit", -1)) != 4:
        errors.append("fixed_activation_bit must be 4")
    if int(source.get("split_seed", -1)) != 42:
        errors.append("split_seed must be 42")
    if int(source.get("calibration_seed", -1)) != 43:
        errors.append("calibration_seed must be 43")
    if source.get("calibration_order") != "balanced":
        errors.append("calibration_order must be balanced")
    if source.get("protected_blocks"):
        errors.append("protected_blocks must be empty")
    bit_map = source.get("bitwidth_map")
    if not isinstance(bit_map, dict) or len(bit_map) != 12:
        errors.append("bitwidth_map must contain 12 blocks")
    if errors:
        raise ValueError("Invalid source result: " + "; ".join(errors))
    return True


def bit_lists_from_source(source):
    validate_source_result(source)
    bit_map = source["bitwidth_map"]
    attention = []
    mlp = []
    for block_index in range(12):
        row = bit_map.get(str(block_index), bit_map.get(block_index))
        if not isinstance(row, dict) or "attn" not in row or "mlp" not in row:
            raise ValueError(f"Missing attn/mlp bit map for block {block_index}")
        attention.append(int(row["attn"]))
        mlp.append(int(row["mlp"]))
    return attention, mlp


def _atomic_json_dump(path, payload):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    os.replace(temporary, path)


@torch.inference_mode()
def cache_fp32_embeddings(encoder, loader, device):
    images = []
    embeddings = []
    case_ids = []
    encoder.eval()
    for batch in loader:
        if set(batch) != {"image", "case_id", "source_index"}:
            raise RuntimeError(f"Unexpected image-only batch fields: {sorted(batch)}")
        image = batch["image"].to(device, non_blocking=True)
        embedding = encoder(image)
        images.append(image.detach().cpu().half())
        embeddings.append(embedding.detach().cpu().half())
        case_ids.append(str(batch["case_id"][0]))
        del image, embedding
    if not images:
        raise ValueError("Image-only calibration loader produced no samples")
    return images, embeddings, case_ids


@torch.inference_mode()
def score_scale_candidate(encoder, images, embeddings, device):
    total = 0.0
    for image, reference in zip(images, embeddings):
        quantized = encoder(image.to(device=device, dtype=torch.float32))
        score = normalized_embedding_mse(
            quantized,
            reference.to(device=device, dtype=torch.float32),
        )
        total += float(score.item())
        del quantized, score
    return total / len(images)


def _scale_summary(values):
    array = np.asarray(list(values.values()), dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "max": float(array.max()),
        "non_default_count": int(np.sum(np.abs(array - 1.0) > 1e-6)),
    }


def _validate_candidates(values):
    candidates = [float(value) for value in values]
    if any(not math.isfinite(value) or value <= 0.0 for value in candidates):
        raise ValueError("Scale candidates must be finite and positive")
    if len(set(candidates)) != len(candidates):
        raise ValueError("Scale candidates must be unique")
    if 1.0 not in candidates:
        raise ValueError("Scale candidates must include the exact 1.0 anchor")
    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_results",
        default=(
            "results/ptqonly_bloutput_balanced_seed43_fixedA4_mean_"
            "b32_wide_split42/results.json"
        ),
    )
    parser.add_argument(
        "--output_dir",
        default="results/ptqonly_bloutput_seed43_mse_scale_search_split42",
    )
    parser.add_argument(
        "--medsam_ckpt", default="checkpoints/medsam_vit_b.pth"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--data_roots",
        nargs="+",
        default=[
            "data/Kvasir-SEG",
            "data/CVC-ColonDB",
            "data/CVC-ClinicDB",
        ],
    )
    parser.add_argument(
        "--dataset_names", nargs="+", default=["Kvasir", "ColonDB", "ClinicDB"]
    )
    parser.add_argument("--cal_sizes", nargs="+", type=int, default=[64, 38, 26])
    parser.add_argument("--calibration_samples", type=int, default=32)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--calibration_seed", type=int, default=43)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_bs", type=int, default=1)
    parser.add_argument("--nw", type=int, default=4)
    parser.add_argument(
        "--scale_candidates",
        nargs="+",
        type=float,
        default=[0.8, 0.9, 1.0, 1.1, 1.2],
    )
    args = parser.parse_args()

    if len(args.data_roots) != len(args.dataset_names):
        raise ValueError("data_roots and dataset_names must align")
    if len(args.cal_sizes) != len(args.data_roots):
        raise ValueError("cal_sizes and data_roots must align")
    candidates = _validate_candidates(args.scale_candidates)
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    result_path = os.path.join(args.output_dir, "results.json")
    set_seed(args.seed)

    with open(args.source_results, "r", encoding="utf-8") as handle:
        source = json.load(handle)
    validate_source_result(source)
    if args.split_seed != 42 or args.calibration_seed != 43:
        raise ValueError("This preregistered experiment requires split42/calibration seed43")
    attention_bits, mlp_bits = bit_lists_from_source(source)

    result = {
        "method": "Fixed mixed-W map + image-only Brevitas MSE scale search",
        "result_label": "bbox-assisted allocation + image-only MSE scale calibration",
        "source_results": os.path.abspath(args.source_results),
        "source_method": source.get("method"),
        "source_final": source.get("final"),
        "source_allocation": {
            "uses_gt_mask": bool(source.get("importance_uses_gt_mask", False)),
            "uses_gt_derived_bbox": True,
            "label_free_claim_allowed_for_complete_pipeline": False,
        },
        "selection": {
            "objective": "mean_per_image_normalized_fp32_encoder_embedding_mse",
            "uses_gt_mask": False,
            "uses_bbox": False,
            "uses_prompt_encoder": False,
            "uses_mask_decoder": False,
            "uses_heldout_data": False,
            "backward_passes": 0,
        },
        "weight_bit_policy": "fixed source AvgW4 block map",
        "activation_bit": 4,
        "weight_quant_granularity": "per_tensor_brevitas",
        "activation_quant_granularity": "per_tensor_brevitas",
        "ptq_only": True,
        "reconstruction_used": False,
        "qat_used": False,
        "full_finetune_used": False,
        "protected_blocks": [],
        "split_seed": int(args.split_seed),
        "calibration_seed": int(args.calibration_seed),
        "calibration_order": "balanced",
        "calibration_samples_requested": int(args.calibration_samples),
        "scale_candidates": candidates,
        "candidate_count": len(candidates) ** 2,
        "bitwidth_map": source["bitwidth_map"],
        "candidate_results": [],
        "heldout_evaluation_run": False,
        "complete": False,
    }
    _atomic_json_dump(result_path, result)

    print("[1/5] Building the mask-free calibration loader ...", flush=True)
    calibration_loader, calibration_metadata = build_image_only_calibration_loader(
        args.data_roots,
        args.cal_sizes,
        args.split_seed,
        args.calibration_seed,
        args.calibration_samples,
        num_workers=args.nw,
    )
    if len(calibration_loader.dataset) != int(args.calibration_samples):
        raise RuntimeError("The image-only calibration budget is not exactly 32 samples")
    result["image_only_calibration"] = calibration_metadata

    print("[2/5] Caching FP32 encoder embeddings ...", flush=True)
    model = sam_model_registry["vit_b"](checkpoint=args.medsam_ckpt).to(device).eval()
    cache_started = time.perf_counter()
    images, embeddings, case_ids = cache_fp32_embeddings(
        model.image_encoder, calibration_loader, device
    )
    cache_elapsed = time.perf_counter() - cache_started
    result["image_only_calibration"]["case_ids"] = case_ids
    result["cache"] = {
        "fp32_forward_passes": len(images),
        "image_bytes_fp16": int(sum(tensor.numel() * tensor.element_size() for tensor in images)),
        "embedding_bytes_fp16": int(
            sum(tensor.numel() * tensor.element_size() for tensor in embeddings)
        ),
        "elapsed_seconds": float(cache_elapsed),
    }

    print("[3/5] Deploying the frozen source map with default A4 scales ...", flush=True)
    model, deployed_map = replace_encoder(
        model,
        attention_bits,
        mlp_bits,
        source["bit_options"],
        protected=[],
        allocation_unit="block",
        fixed_activation_bit=4,
    )
    model.eval()
    if {str(key): value for key, value in deployed_map.items()} != {
        str(key): value for key, value in source["bitwidth_map"].items()
    }:
        raise RuntimeError("Deployed bit map does not match the source result")
    anchor_thresholds = snapshot_activation_thresholds(model.image_encoder)
    anchor_weight_digest = quantlinear_weight_digest(model.image_encoder)
    result["anchor_thresholds"] = anchor_thresholds
    result["anchor_threshold_summary"] = _scale_summary(anchor_thresholds)
    result["anchor_weight_sha256"] = anchor_weight_digest
    _atomic_json_dump(result_path, result)

    print("[4/5] Running the preregistered 25-candidate MSE search ...", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    search_started = time.perf_counter()
    anchor_score = None
    for attention_multiplier, mlp_multiplier in itertools.product(
        candidates, repeat=2
    ):
        thresholds = scaled_activation_thresholds(
            anchor_thresholds, attention_multiplier, mlp_multiplier
        )
        apply_activation_thresholds(model.image_encoder, thresholds)
        verify_activation_thresholds_frozen(model.image_encoder, thresholds)
        score = score_scale_candidate(
            model.image_encoder, images, embeddings, device
        )
        if attention_multiplier == 1.0 and mlp_multiplier == 1.0:
            anchor_score = score
        row = {
            "attention_multiplier": float(attention_multiplier),
            "mlp_multiplier": float(mlp_multiplier),
            "normalized_mse": float(score),
        }
        result["candidate_results"].append(row)
        print(
            f"attn={attention_multiplier:.3f} mlp={mlp_multiplier:.3f} "
            f"normalized_mse={score:.10e}",
            flush=True,
        )
        _atomic_json_dump(result_path, result)

    if anchor_score is None:
        raise RuntimeError("The exact (1.0, 1.0) anchor was not evaluated")
    selected = choose_mse_candidate(result["candidate_results"])
    selected_thresholds = scaled_activation_thresholds(
        anchor_thresholds,
        selected["attention_multiplier"],
        selected["mlp_multiplier"],
    )
    apply_activation_thresholds(model.image_encoder, selected_thresholds)
    scale_verification = verify_activation_thresholds_frozen(
        model.image_encoder, selected_thresholds
    )
    final_weight_digest = quantlinear_weight_digest(model.image_encoder)
    if final_weight_digest != anchor_weight_digest:
        raise RuntimeError("QuantLinear weights changed during scale search")
    search_elapsed = time.perf_counter() - search_started
    result["anchor_normalized_mse"] = float(anchor_score)
    result["selected"] = selected
    result["selection_changed"] = bool(
        selected["attention_multiplier"] != 1.0
        or selected["mlp_multiplier"] != 1.0
    )
    result["selected_thresholds"] = selected_thresholds
    result["selected_threshold_summary"] = _scale_summary(selected_thresholds)
    result["scale_verification"] = scale_verification
    result["final_weight_sha256"] = final_weight_digest
    result["weight_unchanged"] = True
    result["search_cost"] = {
        "fp32_forward_passes": len(images),
        "quantized_forward_passes": len(result["candidate_results"]) * len(images),
        "backward_passes": 0,
        "elapsed_seconds": float(search_elapsed),
        "peak_gpu_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
    }
    print(f"Selected candidate: {selected}", flush=True)

    if not result["selection_changed"]:
        result["stop_reason"] = "MSE search selected the exact default-scale anchor"
        result["complete"] = True
        _atomic_json_dump(result_path, result)
        print(json.dumps({"result_path": os.path.abspath(result_path), "selected": selected}, indent=2), flush=True)
        return

    del images, embeddings, calibration_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[5/5] Running the single held-out evaluation ...", flush=True)
    _, per_domain_eval, _, _, _ = build_loaders(
        args.data_roots,
        args.dataset_names,
        args.cal_sizes,
        1,
        1,
        args.eval_bs,
        1,
        args.split_seed,
        args.seed,
        args.nw,
        calibration_seed=args.calibration_seed,
        calibration_order="balanced",
    )
    evaluation_started = time.perf_counter()
    final_all = eval_all(model, per_domain_eval, args.dataset_names, device)
    evaluation_elapsed = time.perf_counter() - evaluation_started
    result["heldout_evaluation_run"] = True
    result["heldout_samples"] = int(sum(len(loader.dataset) for loader in per_domain_eval))
    result["final"] = final_all["macro"]
    result["final_per_dataset"] = final_all["per_dataset"]
    result["final_per_case"] = final_all["per_case"]
    result["evaluation_elapsed_seconds"] = float(evaluation_elapsed)
    result["split_fingerprint"] = split_fingerprint(
        args.data_roots,
        args.dataset_names,
        args.cal_sizes,
        args.split_seed,
        calibration_seed=args.calibration_seed,
    )
    final = result["final"]
    result["acceptance"] = {
        "dice_threshold": 0.892659,
        "boundary_f1_threshold": 0.389672,
        "hd95_threshold": 29.9884,
        "dice_pass": float(final["mean_dice"]) >= 0.892659,
        "boundary_f1_pass": float(final["mean_boundary_f1"]) >= 0.389672,
        "hd95_pass": float(final["mean_hd95"]) <= 29.9884,
    }
    result["acceptance"]["passed"] = all(
        result["acceptance"][key]
        for key in ("dice_pass", "boundary_f1_pass", "hd95_pass")
    )
    result["complete"] = True
    _atomic_json_dump(result_path, result)
    print(
        json.dumps(
            {
                "result_path": os.path.abspath(result_path),
                "selected": selected,
                "final": result["final"],
                "acceptance": result["acceptance"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
