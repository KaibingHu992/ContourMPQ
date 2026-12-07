"""Utilities for recording official baseline provenance in result JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


_UNIFORM_META = {
    "key": "uniform_ptq",
    "display_name": "Uniform PTQ",
    "method_family": "uniform fixed-bit sanity baseline",
    "default_result_label": "uniform-sanity+MedSAM-FT",
    "source_repo": None,
    "local_path": None,
    "commit_sha": None,
    "branch": None,
    "dirty": None,
    "official_entry": None,
    "official_command_template": None,
    "official_bit_configs": ["CLI --bit"],
    "calibration_size_official": "MedSAM fair calibration split",
    "quantized_modules_official": ["MedSAM image encoder Linear layers"],
    "full_ft_used": False,
    "qat_used": False,
    "reconstruction_used": False,
    "optimization_used": False,
    "mixed_precision_native": False,
}

_OURS_META = {
    "key": "ours_bl_fisher",
    "display_name": "Ours BL-Fisher quant allocation",
    "method_family": "boundary-aware mixed-precision MedSAM quantization",
    "default_result_label": "ours+MedSAM-FT",
    "source_repo": "local MedCore implementation",
    "local_path": "pilot_dual/quant_bl_marginal.py",
    "commit_sha": None,
    "branch": None,
    "dirty": None,
    "official_entry": "pilot_dual/quant_bl_marginal.py",
    "official_command_template": None,
    "official_bit_configs": ["CLI --bit_options / --target_avg_bits"],
    "calibration_size_official": "MedSAM fair calibration split",
    "quantized_modules_official": ["MedSAM image encoder block attn/mlp Linear layers"],
    "full_ft_used": False,
    "qat_used": False,
    "reconstruction_used": False,
    "optimization_used": True,
    "mixed_precision_native": True,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_baseline_manifest(root: Optional[Path] = None) -> Dict[str, Any]:
    repo_root = Path(root) if root is not None else _repo_root()
    manifest_path = repo_root / "baseline_manifest.json"
    if not manifest_path.exists():
        return {"repos": [], "generated_at": None, "missing": True, "manifest_path": str(manifest_path)}
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["manifest_path"] = str(manifest_path)
    return data


def _find_repo(manifest: Dict[str, Any], key: str) -> Dict[str, Any]:
    if key == "uniform_ptq":
        return dict(_UNIFORM_META)
    if key == "ours_bl_fisher":
        return dict(_OURS_META)
    for item in manifest.get("repos", []):
        if item.get("key") == key or item.get("repo_dir") == key or item.get("display_name") == key:
            return dict(item)
    return {
        "key": key,
        "display_name": key,
        "method_family": "unknown",
        "default_result_label": "unknown-adaptation",
        "source_repo": None,
        "local_path": None,
        "commit_sha": None,
        "branch": None,
        "dirty": None,
        "official_entry": None,
        "official_command_template": None,
        "official_bit_configs": [],
        "calibration_size_official": None,
        "quantized_modules_official": [],
        "full_ft_used": False,
        "qat_used": False,
        "reconstruction_used": False,
        "optimization_used": False,
        "mixed_precision_native": False,
    }


def get_baseline_result_metadata(
    method_key: str,
    *,
    official_or_adapted: Optional[str] = None,
    shared_medsam_ft_used: bool = False,
    result_label: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return flat provenance fields to merge into a result JSON."""
    manifest = load_baseline_manifest()
    item = _find_repo(manifest, method_key)
    official_full_ft = bool(item.get("full_ft_used", False))
    meta = {
        "source_repo_key": item.get("key", method_key),
        "source_method_name": item.get("display_name", method_key),
        "source_repo": item.get("source_repo"),
        "source_local_path": item.get("local_path"),
        "commit_sha": item.get("commit_sha"),
        "source_branch": item.get("branch"),
        "source_dirty": item.get("dirty"),
        "official_or_adapted": official_or_adapted or item.get("default_result_label", "official-adapted-to-MedSAM"),
        "result_label": result_label or official_or_adapted or item.get("default_result_label", "official-adapted-to-MedSAM"),
        "method_family": item.get("method_family"),
        "official_task": item.get("official_task"),
        "official_entry": item.get("official_entry"),
        "official_command_template": item.get("official_command_template"),
        "official_bit_configs": item.get("official_bit_configs", []),
        "calib_size": item.get("calibration_size_official"),
        "quantized_modules": item.get("quantized_modules_official", []),
        "official_full_ft_used": official_full_ft,
        "shared_medsam_ft_used": bool(shared_medsam_ft_used),
        "full_ft_used": bool(official_full_ft or shared_medsam_ft_used),
        "qat_used": bool(item.get("qat_used", False)),
        "reconstruction_used": bool(item.get("reconstruction_used", False)),
        "optimization_used": bool(item.get("optimization_used", False)),
        "native_mixed_precision": bool(item.get("mixed_precision_native", False)),
        "baseline_manifest_path": manifest.get("manifest_path"),
        "baseline_manifest_generated_at": manifest.get("generated_at"),
    }
    if overrides:
        meta.update(overrides)
    return meta
