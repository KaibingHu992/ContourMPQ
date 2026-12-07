'''Numerically equivalent helpers for repeated segmentation evaluation.'''

import numpy as np

from pilot_phase1.metrics import (
    _surface_distances,
    compute_assd,
    compute_boundary_f1,
    compute_boundary_iou,
    compute_dice,
    compute_hd95,
    compute_iou,
    compute_nsd,
    compute_surface_hd95,
)


def compute_all_metrics_fast(pred, gt):
    '''Compute the existing metric set while reusing surface distances.'''
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    directed_pred, directed_gt = _surface_distances(pred, gt)
    surface_hd95 = float(max(
        np.percentile(directed_pred, 95),
        np.percentile(directed_gt, 95),
    ))
    assd = float((directed_pred.mean() + directed_gt.mean()) / 2.0)
    if pred.sum() == 0 and gt.sum() == 0:
        nsd_3 = 1.0
    elif pred.sum() == 0 or gt.sum() == 0:
        nsd_3 = 0.0
    else:
        accepted = (directed_pred <= 3).sum() + (directed_gt <= 3).sum()
        nsd_3 = float(accepted / max(len(directed_pred) + len(directed_gt), 1))
    return {
        'dice': compute_dice(pred, gt),
        'iou': compute_iou(pred, gt),
        'boundary_f1': compute_boundary_f1(pred, gt),
        'hd95': compute_hd95(pred, gt),
        'surface_hd95': surface_hd95,
        'assd': assd,
        'nsd_3': nsd_3,
        'boundary_iou_3': compute_boundary_iou(pred, gt, radius=3),
    }


def assert_metric_parity(pred, gt, atol=1e-12):
    '''Fail if the accelerated metric path changes any reported value.'''
    from pilot_phase1.metrics import compute_all_metrics

    reference = compute_all_metrics(pred, gt)
    accelerated = compute_all_metrics_fast(pred, gt)
    for key, expected in reference.items():
        if not np.isclose(accelerated[key], expected, rtol=0.0, atol=atol):
            raise AssertionError(
                f'Metric parity failed for {key}: {accelerated[key]} != {expected}'
            )
    return accelerated
