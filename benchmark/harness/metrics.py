"""Segmentation metrics for brain-extraction masks.

All metrics compare two binary masks in the same voxel grid. Surface distances use the
voxel spacing (mm) from the NIfTI affine so results are comparable across species.

Metrics
-------
dice, jaccard, sensitivity, specificity : overlap measures in [0, 1].
hausdorff95, average_surface_distance : boundary measures in mm.

Example
-------
>>> import nibabel as nib
>>> pred = nib.load("pred_mask.nii.gz")
>>> gt = nib.load("gt_mask.nii.gz")
>>> spacing = tuple(float(z) for z in gt.header.get_zooms()[:3])
>>> scores = all_metrics(pred.get_fdata() > 0.5, gt.get_fdata() > 0.5, spacing)
>>> round(scores["dice"], 3)
0.97
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import ndimage


def _binarize(mask: np.ndarray) -> np.ndarray:
    """Return a boolean array from any numeric mask (threshold at 0.5)."""
    return np.asarray(mask) > 0.5


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice similarity coefficient.

    Parameters
    ----------
    pred, gt : np.ndarray
        Binary (or thresholdable) masks of identical shape.

    Returns
    -------
    float
        2|A and B| / (|A| + |B|). Returns 1.0 if both masks are empty.
    """
    a, b = _binarize(pred), _binarize(gt)
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / denom)


def jaccard(pred: np.ndarray, gt: np.ndarray) -> float:
    """Jaccard index (intersection over union). Returns 1.0 if both empty."""
    a, b = _binarize(pred), _binarize(gt)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def sensitivity(pred: np.ndarray, gt: np.ndarray) -> float:
    """True-positive rate = |pred and gt| / |gt|. NaN-safe (0.0 if gt empty)."""
    a, b = _binarize(pred), _binarize(gt)
    if b.sum() == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / b.sum())


def specificity(pred: np.ndarray, gt: np.ndarray) -> float:
    """True-negative rate = |~pred and ~gt| / |~gt|."""
    a, b = _binarize(pred), _binarize(gt)
    neg = np.logical_not(b)
    if neg.sum() == 0:
        return 0.0
    return float(np.logical_and(np.logical_not(a), neg).sum() / neg.sum())


def _union_bbox(a: np.ndarray, b: np.ndarray) -> Tuple[slice, ...]:
    """Bounding box of a|b grown by 1 voxel (clipped to the array). Every boundary voxel and
    all its 6-neighbours lie inside it, so erosion and EDT restricted to the box are exact."""
    u = a | b
    sl = []
    for ax in range(u.ndim):
        nz = np.flatnonzero(u.any(axis=tuple(i for i in range(u.ndim) if i != ax)))
        sl.append(slice(max(int(nz[0]) - 1, 0), min(int(nz[-1]) + 2, u.shape[ax])))
    return tuple(sl)


def _surface_distances(
    a: np.ndarray, b: np.ndarray, spacing: Tuple[float, float, float]
) -> np.ndarray:
    """Symmetric surface distances (mm) between the boundaries of masks a and b.

    Boundary voxels are those in the mask adjacent to background. Distances are taken
    from each boundary voxel of one mask to the nearest boundary of the other, in both
    directions, and concatenated. Computed inside the union bounding box (+1 voxel), which
    gives bit-identical values to the full grid (same voxels, same C order) much faster.
    """
    a, b = _binarize(a), _binarize(b)
    if a.sum() == 0 or b.sum() == 0:
        return np.array([np.inf])
    sl = _union_bbox(a, b)
    a, b = a[sl], b[sl]
    struct = ndimage.generate_binary_structure(3, 1)
    a_border = np.logical_xor(a, ndimage.binary_erosion(a, struct))
    b_border = np.logical_xor(b, ndimage.binary_erosion(b, struct))
    dt_b = np.asarray(ndimage.distance_transform_edt(~b_border, sampling=spacing))
    dt_a = np.asarray(ndimage.distance_transform_edt(~a_border, sampling=spacing))
    return np.concatenate([dt_b[a_border], dt_a[b_border]])


def hausdorff95(
    pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]
) -> float:
    """95th-percentile symmetric Hausdorff distance in mm (robust to outliers)."""
    d = _surface_distances(pred, gt, spacing)
    return float(np.percentile(d, 95))


def average_surface_distance(
    pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]
) -> float:
    """Average symmetric surface distance (ASSD) in mm."""
    d = _surface_distances(pred, gt, spacing)
    return float(np.mean(d))


def normalized_surface_dice(
    pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float], tau: float = 1.0
) -> float:
    """Normalized Surface Dice (NSD) at tolerance tau (mm): fraction of the two boundaries
    within tau of each other (Metrics Reloaded's clinically-tolerant boundary metric)."""
    a, b = _binarize(pred), _binarize(gt)
    if a.sum() == 0 or b.sum() == 0:
        return 0.0
    from scipy import ndimage
    struct = ndimage.generate_binary_structure(3, 1)
    a_border = np.logical_xor(a, ndimage.binary_erosion(a, struct))
    b_border = np.logical_xor(b, ndimage.binary_erosion(b, struct))
    dt_b = np.asarray(ndimage.distance_transform_edt(~b_border, sampling=spacing))
    dt_a = np.asarray(ndimage.distance_transform_edt(~a_border, sampling=spacing))
    na = int((dt_b[a_border] <= tau).sum()); nb = int((dt_a[b_border] <= tau).sum())
    denom = int(a_border.sum()) + int(b_border.sum())
    return float((na + nb) / denom) if denom else 0.0


def all_metrics(
    pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]
) -> Dict[str, float]:
    """Compute the full metric panel for one mask pair.

    Parameters
    ----------
    pred, gt : np.ndarray
        Masks of identical shape, already in the same (canonical) frame.
    spacing : tuple of float
        Voxel sizes in mm (from ``nibabel`` header ``get_zooms()``).

    Returns
    -------
    dict
        Keys: dice, jaccard, sensitivity, specificity, hd95_mm, assd_mm,
        pred_voxels, gt_voxels, empty_pred (1.0 if predicted mask is empty).
    """
    a, b = _binarize(pred), _binarize(gt)
    a_empty, b_empty = a.sum() == 0, b.sum() == 0
    if b_empty:
        # An empty ground truth is a corrupt/misplaced GT file, never a real target.
        # Without this guard an empty prediction scores a PERFECT 1.0 against it.
        raise ValueError(
            "ground-truth mask is empty - refusing to score (corrupt GT would let an "
            "empty prediction score Dice=1.0)"
        )
    if a_empty and b_empty:
        hd95_mm = assd_mm = 0.0
    elif a_empty or b_empty:
        hd95_mm = assd_mm = float("inf")  # one empty: distances undefined, do not compute
    else:
        d = _surface_distances(a, b, spacing)   # once for both (was computed twice)
        hd95_mm = float(np.percentile(d, 95))
        assd_mm = float(np.mean(d))
    return {
        "dice": dice(a, b),
        "jaccard": jaccard(a, b),
        "sensitivity": sensitivity(a, b),
        "specificity": specificity(a, b),
        "hd95_mm": hd95_mm,
        "assd_mm": assd_mm,
        "pred_voxels": float(a.sum()),
        "gt_voxels": float(b.sum()),
        "empty_pred": 1.0 if a_empty else 0.0,
    }
