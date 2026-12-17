"""Write a method's raw output as a binary uint8 brain mask on the INPUT voxel grid.

Usage: _finalize_mask.py <pred> <ref_input> <out> [--thr 0.5] [--label N] [--resample] [--lcc]

- pred on the same grid as ref (shape equal, affine within 1e-3 mm): copied voxel-for-voxel.
- pred on another grid: refused unless --resample, which resamples nearest-neighbour through
  world coordinates (use only when the tool returns its own resampled space).
- --label N keeps voxels == N (label maps); otherwise voxels > --thr.
- --lcc keeps the largest connected component (only for tools whose published pipeline does it).
An empty mask is still written (exit 0) so the harness scores it as failed_empty, not a crash.
"""
from __future__ import annotations

import argparse
import sys

import nibabel as nib
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pred")
    p.add_argument("ref")
    p.add_argument("out")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--label", type=int, default=None)
    p.add_argument("--resample", action="store_true")
    p.add_argument("--lcc", action="store_true")
    a = p.parse_args()

    ref = nib.load(a.ref)
    pr = nib.load(a.pred)
    data = np.asanyarray(pr.dataobj)
    if data.ndim > 3:
        data = data.reshape(data.shape[:3] + (-1,))[..., 0]
    m = (data == a.label) if a.label is not None else (data > a.thr)
    same = m.shape == ref.shape[:3] and np.allclose(pr.affine, ref.affine, atol=1e-3)
    if not same and not a.resample:
        po, ro = nib.io_orientation(pr.affine), nib.io_orientation(ref.affine)
        if not np.array_equal(po, ro):
            # tool returned the same voxels in another axis order/sign: map back exactly
            m = nib.apply_orientation(m, nib.orientations.ornt_transform(po, ro))
            print("finalize: reoriented pred axes to input axes", file=sys.stderr)
        if m.shape != ref.shape[:3]:
            sys.exit(f"finalize: grid mismatch pred {m.shape} vs input {ref.shape[:3]} (no --resample)")
        print("finalize: pred header differs from input; voxel order matched", file=sys.stderr)
    elif not same:
        from nibabel.processing import resample_from_to
        img = nib.Nifti1Image(m.astype(np.uint8), pr.affine)
        m = np.asanyarray(resample_from_to(img, (ref.shape[:3], ref.affine), order=0).dataobj) > 0
    if a.lcc and m.any():
        from scipy import ndimage
        lab, n = ndimage.label(m)
        if n > 1:
            c = np.bincount(lab.ravel()); c[0] = 0
            m = lab == c.argmax()
    h = ref.header.copy()
    h.set_data_dtype(np.uint8)
    h.set_slope_inter(1, 0)
    out = nib.Nifti1Image(m.astype(np.uint8), ref.affine, h)
    out.set_qform(ref.affine, code=int(ref.header["qform_code"]) or 1)
    out.set_sform(ref.affine, code=int(ref.header["sform_code"]) or 1)
    out.to_filename(a.out)
    vol = float(m.sum() * np.prod(ref.header.get_zooms()[:3])) / 1000.0
    print(f"finalize: {int(m.sum())} vox, {vol:.2f} mL", file=sys.stderr)


if __name__ == "__main__":
    main()
