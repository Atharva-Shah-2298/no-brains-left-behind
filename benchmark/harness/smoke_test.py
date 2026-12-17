"""Self-contained correctness check for the orientation harness (no external data).

Validates that (a) every one of the 48 axis orientations round-trips exactly (inverse of a
reoriented mask recovers the original, Dice = 1.0), and (b) SO(3) rotate-then-invert stays
high (bounded only by interpolation), and (c) the metrics behave sanely.
"""
from __future__ import annotations

# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
import numpy as np
import nibabel as nib

import metrics
import orient


def _synthetic() -> nib.Nifti1Image:
    """A 64^3 head-like volume with an off-center ellipsoid 'brain' and anisotropic voxels."""
    n = 64
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n]
    cx, cy, cz = 30, 34, 32
    ell = ((xx - cx) / 16) ** 2 + ((yy - cy) / 20) ** 2 + ((zz - cz) / 14) ** 2
    img = np.where(ell < 1.0, 200.0, 0.0) + np.where(ell < 2.0, 60.0, 0.0)
    affine = np.diag([0.5, 0.7, 1.0, 1.0])  # anisotropic on purpose
    return nib.Nifti1Image(img.astype(np.float32), affine)


def main() -> None:
    img = _synthetic()
    data = np.asanyarray(img.dataobj)
    gt = data > 150.0  # the 'brain'

    # (a) 48 axis orientations must round-trip exactly.
    worst = 1.0
    for ornt in orient.all_axis_orientations():
        v_img, inverse = orient.reorient_axis(img, ornt)
        v_mask = np.asanyarray(v_img.dataobj) > 150.0   # 'prediction' in the rotated frame
        back = inverse(v_mask)
        d = metrics.dice(back, gt)
        worst = min(worst, d)
    assert worst == 1.0, f"axis round-trip broken, worst Dice={worst}"
    print(f"[axis48] all 48 orientations round-trip exactly (worst Dice = {worst:.4f})")

    # (b) SO(3): rotate the mask and invert; Dice should be high (interpolation-limited).
    dices = []
    for _angle, rot in orient.sampled_so3_rotations(seed=7, n=8):
        v_img, inverse = orient.reorient_so3(img, rot, order=1)
        v_mask = np.asanyarray(v_img.dataobj) > 150.0
        back = inverse(v_mask)
        dices.append(metrics.dice(back, gt))
    print(f"[so3] rotate+invert Dice: min={min(dices):.3f} mean={np.mean(dices):.3f} "
          f"(identity={dices[0]:.3f})")
    assert dices[0] > 0.999, "identity SO(3) should be ~perfect"
    assert min(dices) > 0.85, f"SO(3) round-trip too lossy: {min(dices):.3f}"

    # (c) metric sanity.
    spacing = (0.5, 0.7, 1.0)
    m = metrics.all_metrics(gt, gt, spacing)
    assert abs(m["dice"] - 1.0) < 1e-9 and m["hd95_mm"] == 0.0
    empty = np.zeros_like(gt)
    assert metrics.dice(empty, gt) == 0.0 and metrics.all_metrics(empty, gt, spacing)["empty_pred"] == 1.0
    print(f"[metrics] self-Dice=1.0, HD95=0mm; empty-pred Dice=0.0, flagged. spacing={spacing}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
