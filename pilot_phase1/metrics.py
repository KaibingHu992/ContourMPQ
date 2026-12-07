# -*- coding: utf-8 -*-
"""
Segmentation evaluation metrics for pilot study.

Provides: Dice, IoU, Boundary F1, HD95, ASSD, NSD, Boundary IoU.
"""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def compute_dice(pred, gt):
    """
    Dice coefficient.

    Args:
        pred: binary prediction (H, W), values in {0, 1}
        gt: binary ground truth (H, W), values in {0, 1}

    Returns:
        float: Dice score in [0, 1]
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0

    intersection = (pred & gt).sum()
    return 2.0 * intersection / (pred.sum() + gt.sum() + 1e-8)


def compute_iou(pred, gt):
    """Intersection over Union (Jaccard index)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0

    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    return intersection / (union + 1e-8)


def _extract_boundary(mask, radius=2):
    """Extract a boundary band from a binary mask."""
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return mask

    struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    dilated = binary_dilation(mask, structure=struct)
    eroded = binary_erosion(mask, structure=struct)
    return dilated & (~eroded)


def _surface(mask):
    """One-pixel object surface used by distance metrics."""
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return mask
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask & (~eroded)


def _surface_distances(pred, gt):
    """Return directed surface distances pred->gt and gt->pred."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return np.asarray([0.0]), np.asarray([0.0])
    if pred.sum() == 0 or gt.sum() == 0:
        worst = float(max(pred.shape))
        return np.asarray([worst]), np.asarray([worst])

    pred_surface = _surface(pred)
    gt_surface = _surface(gt)
    dist_to_gt = distance_transform_edt(~gt_surface)
    dist_to_pred = distance_transform_edt(~pred_surface)
    return dist_to_gt[pred_surface], dist_to_pred[gt_surface]


def compute_boundary_f1(pred, gt, radius=2):
    """Boundary F1-score with a pixel-tolerance radius."""
    pred_boundary = _extract_boundary(pred, radius)
    gt_boundary = _extract_boundary(gt, radius)

    if pred_boundary.sum() == 0 and gt_boundary.sum() == 0:
        return 1.0
    if pred_boundary.sum() == 0 or gt_boundary.sum() == 0:
        return 0.0

    struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    gt_dilated = binary_dilation(gt_boundary, structure=struct)
    pred_dilated = binary_dilation(pred_boundary, structure=struct)

    precision = (pred_boundary & gt_dilated).sum() / (pred_boundary.sum() + 1e-8)
    recall = (gt_boundary & pred_dilated).sum() / (gt_boundary.sum() + 1e-8)
    return float(2 * precision * recall / (precision + recall + 1e-8))


def compute_boundary_iou(pred, gt, radius=3):
    """IoU of boundary bands, useful when Dice/IoU are saturated."""
    pred_boundary = _extract_boundary(pred, radius)
    gt_boundary = _extract_boundary(gt, radius)

    if pred_boundary.sum() == 0 and gt_boundary.sum() == 0:
        return 1.0
    if pred_boundary.sum() == 0 or gt_boundary.sum() == 0:
        return 0.0

    intersection = (pred_boundary & gt_boundary).sum()
    union = (pred_boundary | gt_boundary).sum()
    return float(intersection / (union + 1e-8))


def compute_hd95(pred, gt):
    """95th percentile Hausdorff Distance in pixels.

    Keep the original foreground-distance definition for comparability with
    previous experiment tables; ASSD/NSD use explicit surface distances.
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float(max(pred.shape))

    dist_to_gt = distance_transform_edt(~gt)
    dist_to_pred = distance_transform_edt(~pred)
    d_pred_to_gt = dist_to_gt[pred]
    d_gt_to_pred = dist_to_pred[gt]

    hd95_pred_to_gt = np.percentile(d_pred_to_gt, 95)
    hd95_gt_to_pred = np.percentile(d_gt_to_pred, 95)
    return float(max(hd95_pred_to_gt, hd95_gt_to_pred))


def compute_surface_hd95(pred, gt):
    """Standard symmetric 95th-percentile distance between mask surfaces."""
    d_pred_to_gt, d_gt_to_pred = _surface_distances(pred, gt)
    return float(max(
        np.percentile(d_pred_to_gt, 95),
        np.percentile(d_gt_to_pred, 95),
    ))


def compute_assd(pred, gt):
    """Average symmetric surface distance in pixels. Lower is better."""
    d_pred_to_gt, d_gt_to_pred = _surface_distances(pred, gt)
    return float((d_pred_to_gt.mean() + d_gt_to_pred.mean()) / 2.0)


def compute_nsd(pred, gt, tolerance=3):
    """Normalized surface Dice at a fixed pixel tolerance. Higher is better."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    d_pred_to_gt, d_gt_to_pred = _surface_distances(pred, gt)
    ok_pred = (d_pred_to_gt <= tolerance).sum()
    ok_gt = (d_gt_to_pred <= tolerance).sum()
    denom = len(d_pred_to_gt) + len(d_gt_to_pred)
    return float((ok_pred + ok_gt) / max(denom, 1))


def compute_all_metrics(pred, gt):
    """
    Compute all segmentation metrics.

    Returns:
        dict with keys: dice, iou, boundary_f1, hd95, assd, nsd_3, boundary_iou_3
    """
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    return {
        "dice": compute_dice(pred, gt),
        "iou": compute_iou(pred, gt),
        "boundary_f1": compute_boundary_f1(pred, gt),
        "hd95": compute_hd95(pred, gt),
        "surface_hd95": compute_surface_hd95(pred, gt),
        "assd": compute_assd(pred, gt),
        "nsd_3": compute_nsd(pred, gt, tolerance=3),
        "boundary_iou_3": compute_boundary_iou(pred, gt, radius=3),
    }
