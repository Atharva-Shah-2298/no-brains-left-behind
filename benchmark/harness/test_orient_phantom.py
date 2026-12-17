"""Asymmetric-phantom orientation harness test.

A symmetric sphere is rotation-invariant and cannot catch a reorient/inverse bug: any wrong
inverse still scores Dice 1.0 against a symmetric target. This test uses an ASYMMETRIC
phantom (an off-center ellipsoid with a distinct corner notch and an anisotropic voxel
grid) so that a wrong axis relabel, a missing flip, or a broken SO(3) inverse produces a
Dice well below 1.0.

Checks
------
1. axis48 round-trip: for each of the 48 signed axis permutations, reorient the phantom
   then map a "perfect prediction" (the reoriented mask itself) back through the harness
   inverse; the recovered mask must equal the original (Dice == 1.0).
2. SO(3) identity: the identity rotation must recover Dice == 1.0 in both voxel-space and
   world-space paths (this exercises the isotropic resample round trip too).

Exit code is non-zero on any failure so the sbatch job fails loudly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HARNESS = Path("/N/scratch/atsubhas/brain-extraction-methods/harness")
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))

import nibabel as nib  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import metrics  # noqa: E402
import orient  # noqa: E402


def make_asymmetric_phantom() -> nib.Nifti1Image:
    """Build an anisotropic, chirally-asymmetric binary phantom.

    Off-center ellipsoid with unequal semi-axes plus a cut-out corner notch. The affine has
    anisotropic zooms (0.5, 0.8, 1.2 mm) so the world-space path is genuinely exercised.
    """
    shape = (40, 48, 56)
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    # Off-center ellipsoid (center shifted toward one corner; unequal radii).
    cz, cy, cx = 16.0, 20.0, 30.0
    rz, ry, rx = 10.0, 16.0, 20.0
    ell = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    mask = ell.copy()
    # Distinct corner notch: remove a box at one octant so the shape is chiral.
    mask[int(cz):, int(cy):, int(cx):] = False
    # A second small asymmetric bump so no reflection symmetry survives.
    bump = ((zz - 8) ** 2 + (yy - 8) ** 2 + (xx - 10) ** 2) <= 9
    mask = np.logical_or(mask, bump)
    affine = np.diag([0.5, 0.8, 1.2, 1.0]).astype(float)
    img = nib.Nifti1Image(mask.astype(np.float32), affine)
    img.header.set_zooms((0.5, 0.8, 1.2))
    return img


def _is_asymmetric(mask: np.ndarray) -> bool:
    """Confirm the phantom is not invariant under any axis flip (guards the guard)."""
    for ax in range(3):
        if np.array_equal(mask, np.flip(mask, axis=ax)):
            return False
    return True


def test_axis48_roundtrip(img: nib.Nifti1Image) -> None:
    original = np.asanyarray(img.dataobj) > 0.5
    assert _is_asymmetric(original), "phantom is axis-symmetric; test cannot catch bugs"
    n_fail = 0
    for idx, ornt in enumerate(orient.all_axis_orientations()):
        v_img, inverse = orient.reorient_axis(img, ornt)
        reoriented_mask = np.asanyarray(v_img.dataobj) > 0.5  # perfect prediction
        recovered = inverse(reoriented_mask)
        d = metrics.dice(recovered, original)
        if not np.isclose(d, 1.0):
            n_fail += 1
            print(f"  [FAIL] axis_{idx:02d} ornt={ornt.tolist()} dice={d:.4f}")
    assert n_fail == 0, f"{n_fail}/48 axis orientations failed round-trip"
    print("  [PASS] axis48 round-trip: all 48 orientations recover Dice=1.0")


def test_so3_identity(img: nib.Nifti1Image) -> None:
    original = np.asanyarray(img.dataobj) > 0.5
    for world in (False, True):
        v_img, inverse = orient.reorient_so3(
            img, Rotation.identity(), order=0, world_space=world
        )
        pred = np.asanyarray(v_img.dataobj) > 0.5
        recovered = inverse(pred)
        d = metrics.dice(recovered, original)
        space = "world" if world else "voxel"
        assert np.isclose(d, 1.0), f"SO(3) identity ({space}) dice={d:.4f} != 1.0"
        print(f"  [PASS] SO(3) identity ({space}-space): Dice=1.0")


def main() -> int:
    img = make_asymmetric_phantom()
    n = int((np.asanyarray(img.dataobj) > 0.5).sum())
    print(f"asymmetric phantom: shape={img.shape} zooms={img.header.get_zooms()[:3]} "
          f"maskvox={n}")
    try:
        test_axis48_roundtrip(img)
        test_so3_identity(img)
    except AssertionError as exc:
        print(f"PHANTOM ORIENTATION TEST FAILED: {exc}")
        return 1
    print("PHANTOM ORIENTATION TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
