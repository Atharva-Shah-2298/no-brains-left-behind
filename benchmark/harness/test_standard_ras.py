"""Phantom check for run_method `--standard ras` (PROTOCOL §3 closest-RAS standard orientation).

1. Round trip: a RAS head phantom with anisotropic voxels is stored as PIR (exact header
   reorientation). to_standard('ras') on the PIR file must give the RAS array, the RAS GT and the
   RAS zooms, and back() must return the PIR array exactly.
2. Harness, exact: a voxelwise threshold "method" (orientation-invariant by construction) run
   through evaluate_subject on PIR input with --standard ras and --standard native, and on the RAS
   input: identical metric rows and identical saved masks (all on the PIR / RAS input grids).
3. Harness, real header-respecting method: FSL BET (run_fsl_bet.sh) on the PIR input, native vs
   ras; saved masks (both on the PIR grid) are compared voxelwise.
Usage: python test_standard_ras.py   (exit 1 on any failure of checks 1-2; check 3 is reported)
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

import run_method as RM

HERE = Path(__file__).resolve().parent
THRESH = """#!/bin/bash
/home/athshah/miniconda3/envs/bex-harness/bin/python - "$1" "$2" <<'PY'
import sys, nibabel as nib, numpy as np
i = nib.load(sys.argv[1]); d = np.asanyarray(i.dataobj)
nib.save(nib.Nifti1Image((d > 60).astype(np.uint8), i.affine, i.header), sys.argv[2])
PY
"""


def phantom(td: Path) -> dict:
    sh, z = (96, 112, 80), (1.0, 1.2, 0.9)
    g = np.indices(sh).astype(float)
    c = [(s - 1) / 2 for s in sh]
    r = sum(((g[k] - c[k] - 3 * (k == 1)) * z[k] / (34, 40, 30)[k]) ** 2 for k in range(3))
    head = sum(((g[k] - c[k]) * z[k] / (44, 52, 36)[k]) ** 2 for k in range(3))
    img = np.where(r < 1, 100.0, np.where(head < 1, 40.0, 0.0))
    img += np.where((head < 1) & (head > 0.85), 90.0, 0.0)          # bright scalp shell
    img += np.random.default_rng(0).normal(0, 3, sh)
    aff = np.diag(list(z) + [1.0])
    aff[:3, 3] = [-48, -60, -36]
    ras_img = nib.Nifti1Image(img.astype(np.float32), aff)
    ras_gt = nib.Nifti1Image((r < 1).astype(np.uint8), aff)
    to_pir = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R", "A", "S")),
                                             nib.orientations.axcodes2ornt(("P", "I", "R")))
    pir_img, pir_gt = ras_img.as_reoriented(to_pir), ras_gt.as_reoriented(to_pir)
    assert nib.aff2axcodes(pir_img.affine) == ("P", "I", "R")
    paths = {}
    for k, v in dict(ras_img=ras_img, ras_gt=ras_gt, pir_img=pir_img, pir_gt=pir_gt).items():
        paths[k] = td / f"{k}.nii.gz"
        nib.save(v, paths[k])
    return paths


def run(wrapper: Path, image: Path, gt: Path, standard: str, mdir: Path, species="human"):
    a = argparse.Namespace(method="t", wrapper=str(wrapper), image=str(image), gt=str(gt),
                           species=species, gt_tier="test", so3=-1, max_axis=1, seed=12345,
                           timeout=600, gpu=False, save_mask=str(mdir), dataset="phantom",
                           subject="s", standard=standard)
    rows = RM.evaluate_subject(a)
    mask = np.asanyarray(nib.load(mdir / "human" / "phantom" / "t" / "s.nii.gz").dataobj)
    keep = ("ok", "dice", "jaccard", "hd95_mm", "assd_mm", "pred_voxels", "gt_voxels",
            "sensitivity", "specificity")
    return {k: rows[0].get(k) for k in keep}, mask


def main() -> int:
    fails = 0
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        p = phantom(td)
        # 1. round trip
        pir = nib.load(p["pir_img"])
        pir_gt = np.asanyarray(nib.load(p["pir_gt"]).dataobj) > 0
        std, gstd, sp, back = RM.to_standard(pir, pir_gt, pir.header.get_zooms(), "ras")
        ras = nib.load(p["ras_img"])
        ok1 = (np.array_equal(np.asanyarray(std.dataobj), np.asanyarray(ras.dataobj))
               and np.allclose(std.affine, ras.affine)
               and np.array_equal(gstd, np.asanyarray(nib.load(p["ras_gt"]).dataobj) > 0)
               and np.allclose(sp, ras.header.get_zooms()[:3])
               and np.array_equal(back(gstd), pir_gt))
        print(f"1 round trip PIR->RAS->PIR exact (array, affine, GT, zooms): {ok1}")
        fails += not ok1
        # 2. exact harness check with an orientation-invariant voxelwise method
        w = td / "run_thresh.sh"
        w.write_text(THRESH)
        r_ras, m_ras = run(w, p["pir_img"], p["pir_gt"], "ras", td / "m1")
        r_nat, m_nat = run(w, p["pir_img"], p["pir_gt"], "native", td / "m2")
        r_ref, m_ref = run(w, p["ras_img"], p["ras_gt"], "native", td / "m3")
        # ras on PIR == native on the RAS file exactly (same arrays); native on PIR scores the same
        # masks in another voxel order, so the ASSD mean may differ in the last ulp (sum order)
        close = all(abs(float(r_nat[k]) - float(r_ras[k])) <= 1e-12 * max(1.0, abs(float(r_ras[k])))
                    for k in r_ras)
        ok2 = (r_ras == r_ref and close and np.array_equal(m_ras, m_nat)
               and np.array_equal(back(np.asanyarray(m_ref)), m_ras))
        print(f"2 threshold method: ras(PIR) == native(RAS file) rows exactly, native(PIR) within "
              f"1e-12, saved masks identical: {ok2}  (dice {r_ras['dice']:.4f})")
        fails += not ok2
        # 3. FSL BET, native vs ras on the PIR input
        bet = HERE.parent / "methods_grg1" / "run_fsl_bet.sh"
        b_ras, bm_ras = run(bet, p["pir_img"], p["pir_gt"], "ras", td / "b1")
        b_nat, bm_nat = run(bet, p["pir_img"], p["pir_gt"], "native", td / "b2")
        a, b = bm_ras > 0, bm_nat > 0
        d = 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
        print(f"3 fsl_bet PIR input: native vs ras masks identical={np.array_equal(a, b)} "
              f"Dice(native, ras)={d:.6f}; Dice vs GT native {b_nat['dice']:.4f} ras {b_ras['dice']:.4f}")
    print("PASS" if not fails else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
