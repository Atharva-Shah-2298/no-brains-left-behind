"""Normalized Surface Dice (and HD95/ASSD cross-check) from saved predicted masks + GT (PROTOCOL §5).

Inputs
  --masks DIR (default ~/bex_results/masks): <species>/<dataset>/<method>/<subject>.nii.gz  (standard orientation;
          files with "__<orientation>" are battery variants and are ignored)
  GT: gt_path of the manifest row (species, dataset, subject); --manifest TSV overrides with the sweep's own
      manifest (columns subject_id, dataset, gt_path|mask_path, species).
Output
  --out CSV (default benchmark/analysis/out/nsd_from_masks.csv), one row per mask, appended (resume: rows already
  present are skipped). Columns: method, species, dataset, subject, tau_vox_mm, nsd1_vox, nsd2_vox, nsd1_mm, nsd2_mm,
  hd95_mm, assd_mm, dice, pred_voxels, gt_voxels, spacing, status.
Definitions
  Boundary = mask XOR its 6-connected erosion (as harness/metrics.py). Distances: Euclidean distance transform with
  sampling = GT voxel spacing (mm), computed on the bounding box of pred | gt padded by 3 voxels (exact: every
  boundary voxel lies inside the box). NSD(tau) = (#pred-boundary within tau of gt-boundary + #gt-boundary within
  tau of pred-boundary) / (#pred-boundary + #gt-boundary).
  "GT voxel" tau = k x mean GT voxel spacing (k = 1, 2): the same voxel unit as hd95_vox in aggregate_v2.
  mm variants use tau = 1 mm and 2 mm. "Within tau" is d <= tau x (1 + 1e-3): without the tolerance, a 1-voxel
  distance on a 1.0 x 1.0 x 0.9999 mm grid (mean spacing 0.99997) would fall just outside tau = 1 GT voxel.
  Empty prediction -> NSD 0, HD95/ASSD inf. Shape/affine mismatch with the GT -> status grid_mismatch, no metrics.
CPU: --jobs worker processes (default 1; keep <= 2 while the sweep runs). Each mask is ~1-10 s for human 1 mm.

Usage: python nsd_from_masks.py [--masks DIR] [--out CSV] [--methods a,b] [--datasets x,y] [--limit N] [--jobs 1]
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common as C

TAU_RTOL = 1e-3

FIELDS = ["method", "species", "dataset", "subject", "status", "tau_vox_mm", "nsd1_vox", "nsd2_vox", "nsd1_mm",
          "nsd2_mm", "hd95_mm", "assd_mm", "dice", "pred_voxels", "gt_voxels", "spacing", "mask_path", "gt_path"]


def surface_metrics(pred: np.ndarray, gt: np.ndarray, spacing, taus_mm) -> dict:
    from scipy import ndimage
    a, b = pred.astype(bool), gt.astype(bool)
    na, nb = int(a.sum()), int(b.sum())
    res = dict(pred_voxels=na, gt_voxels=nb, dice=2 * int((a & b).sum()) / (na + nb) if na + nb else 1.0)
    if na == 0 or nb == 0:
        res.update({f"nsd_{t}": 0.0 for t in taus_mm}, hd95_mm=float("inf"), assd_mm=float("inf"))
        return res
    u = a | b
    idx = np.argwhere(u)
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, u.shape)
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    a, b = a[sl], b[sl]
    st = ndimage.generate_binary_structure(3, 1)
    ab = a ^ ndimage.binary_erosion(a, st)
    bb = b ^ ndimage.binary_erosion(b, st)
    dt_b = ndimage.distance_transform_edt(~bb, sampling=spacing)
    dt_a = ndimage.distance_transform_edt(~ab, sampling=spacing)
    da, db = dt_b[ab], dt_a[bb]
    alld = np.concatenate([da, db])
    res.update(hd95_mm=float(np.percentile(alld, 95)), assd_mm=float(alld.mean()))
    for t in taus_mm:
        te = t * (1 + TAU_RTOL)
        res[f"nsd_{t}"] = float(((da <= te).sum() + (db <= te).sum()) / (len(da) + len(db)))
    return res


def one(job):
    m, sp, ds, s, mp, gp = job
    import nibabel as nib
    row = dict(method=m, species=sp, dataset=ds, subject=s, mask_path=mp, gt_path=gp)
    try:
        gi, pi = nib.load(gp), nib.load(mp)
        if gi.shape[:3] != pi.shape[:3] or not np.allclose(gi.affine, pi.affine, atol=1e-3):
            row["status"] = "grid_mismatch"
            return row
        sp_ = tuple(float(z) for z in gi.header.get_zooms()[:3])
        tv = float(np.mean(sp_))
        # masks/GTs stored as X×Y×Z×1 (SynthStrip EPI/DWI): drop trailing singleton axes, as run_method._vol3d
        g = np.asanyarray(gi.dataobj).reshape(gi.shape[:3]) > 0.5
        p = np.asanyarray(pi.dataobj).reshape(pi.shape[:3]) > 0.5
        taus = [tv, 2 * tv, 1.0, 2.0]
        r = surface_metrics(p, g, sp_, taus)
        row.update(status="ok", tau_vox_mm=tv, nsd1_vox=r[f"nsd_{tv}"], nsd2_vox=r[f"nsd_{2 * tv}"],
                   nsd1_mm=r["nsd_1.0"], nsd2_mm=r["nsd_2.0"], hd95_mm=r["hd95_mm"], assd_mm=r["assd_mm"],
                   dice=r["dice"], pred_voxels=r["pred_voxels"], gt_voxels=r["gt_voxels"],
                   spacing="x".join(f"{z:.4g}" for z in sp_))
    except Exception as e:  # unreadable file: record, do not stop the batch
        row["status"] = f"error: {str(e)[:120]}"
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", default=str(C.MASKS))
    ap.add_argument("--manifest", default="", help="sweep manifest TSV overriding GT paths")
    ap.add_argument("--out", default=str(C.OUT_DEFAULT / "nsd_from_masks.csv"))
    ap.add_argument("--methods", default="")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--subjects", default="", help="comma list of subject ids")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new masks (testing)")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    man = C.load_manifests()
    gt = {k: r["gt_path"] for k, r in man.items()}
    if a.manifest:
        with open(a.manifest) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                p = r.get("gt_path") or r.get("mask_path", "")
                p = p if os.path.isabs(p) else str((Path(a.manifest).parent / p).resolve())
                gt[(r.get("species") or "human", r["dataset"], r["subject_id"])] = p
    want_m = set(filter(None, a.methods.split(",")))
    want_d = set(filter(None, a.datasets.split(",")))
    want_s = set(filter(None, a.subjects.split(",")))
    out = Path(a.out)
    done = set()
    if out.exists():
        with out.open() as fh:
            done = {(r["method"], r["species"], r["dataset"], r["subject"]) for r in csv.DictReader(fh)}
    jobs, missing_gt = [], 0
    root = Path(a.masks).expanduser()
    for mp in sorted(root.glob("*/*/*/*.nii.gz")):
        s = mp.name[:-7]
        if "__" in s:
            continue
        m, ds, sp = mp.parent.name, mp.parent.parent.name, mp.parent.parent.parent.name
        m = C.norm_method(m)
        if (want_m and m not in want_m) or (want_d and ds not in want_d) or (want_s and s not in want_s):
            continue
        if (m, sp, ds, s) in done:
            continue
        g = gt.get((sp, ds, s))
        if not g or not os.path.exists(g):
            missing_gt += 1
            continue
        jobs.append((m, sp, ds, s, str(mp), g))
        if a.limit and len(jobs) >= a.limit:
            break
    print(f"masks to score: {len(jobs)} (already done {len(done)}, no GT {missing_gt})")
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        it = map(one, jobs) if a.jobs <= 1 else ProcessPoolExecutor(a.jobs).map(one, jobs)
        for row in it:
            w.writerow({k: C.fmt(v) for k, v in row.items()})
            fh.flush()
            print(f"{row['method']} {row['dataset']} {row['subject']}: {row['status']} "
                  f"nsd1v={C.fmt(row.get('nsd1_vox', ''))} nsd2v={C.fmt(row.get('nsd2_vox', ''))}")


if __name__ == "__main__":
    main()
