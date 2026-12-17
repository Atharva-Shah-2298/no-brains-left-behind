"""grg1 cross-species wrapper smoke test (one standard-orientation run per method x species).

Runs methods_grg1/run_<method>.sh exactly as run_method.py does (bash wrapper in out [--gpu],
BEX_SPECIES exported, input in a fresh temp dir) on the smoke subject of each species, then
classifies the outcome with the PROTOCOL.md §5 status codes and checks the mask:
voxel grid + affine identical to the input, volume, Dice vs GT when the smoke subject has one,
inside/outside intensity ratio, connected components.

Smoke subjects: $SMOKE_ROOT/<species>/image.nii.gz [+ mask.nii.gz]
(default /home/athshah/bex-grg1/smoke). Results are appended to $SMOKE_ROOT/smoke_results.tsv;
predicted masks go to $SMOKE_ROOT/pred/, wrapper stderr to $SMOKE_ROOT/logs/.

Usage: python smoke_grg1.py --method nbest --species macaque,marmoset [--gpu|--cpu] [--timeout S]
GPU runs hold an exclusive flock on $BEX_GPU_LOCK (one GPU smoke job at a time on grg1).
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import os
import subprocess
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from run_method import run_group  # same process-group timeout handling as the harness

HARNESS = Path(__file__).resolve().parent
METHODS = HARNESS.parent / "methods_grg1"
SMOKE = Path(os.environ.get("SMOKE_ROOT", "/home/athshah/bex-grg1/smoke"))
GPU_LOCK = os.environ.get("BEX_GPU_LOCK", "/home/athshah/bex-grg1/gpu.lock")
FIELDS = ["date", "method", "species", "status", "rc", "seconds", "device", "vox", "vol_ml",
          "gt_vol_ml", "dice", "io_ratio", "n_cc", "error"]


def registry_defaults(method: str) -> dict:
    try:
        import registry_grg1  # noqa: PLC0415
        return registry_grg1.REGISTRY.get(method, {})
    except Exception:  # noqa: BLE001
        return {}


def run_one(method: str, species: str, gpu: bool, timeout: int) -> dict:
    sdir = SMOKE / species
    img_path = sdir / "image.nii.gz"
    row = {"date": time.strftime("%Y-%m-%d %H:%M"), "method": method, "species": species,
           "device": "cuda" if gpu else "cpu"}
    wrapper = METHODS / f"run_{method}.sh"
    if not img_path.exists():
        return {**row, "status": "no_smoke_subject", "error": str(img_path)}
    img = nib.as_closest_canonical(nib.load(img_path))  # PROTOCOL §3 standard orientation
    gt = None
    if (sdir / "mask.nii.gz").exists():
        gt = np.asanyarray(nib.as_closest_canonical(nib.load(sdir / "mask.nii.gz")).dataobj) > 0.5
    (SMOKE / "pred").mkdir(exist_ok=True)
    (SMOKE / "logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        inp, out = Path(td) / "in.nii.gz", Path(td) / "mask.nii.gz"
        nib.save(img, inp)
        cmd = ["bash", str(wrapper), str(inp), str(out)] + (["--gpu"] if gpu else [])
        env = dict(os.environ, BEX_SPECIES=species)
        lock = open(GPU_LOCK, "w") if gpu else None
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.time()
        try:
            p = run_group(cmd, env, timeout)
            rc, err = p.returncode, (p.stdout[-3000:] + "\n" + p.stderr[-6000:])
        except subprocess.TimeoutExpired as e:
            rc, err = -9, f"timeout after {timeout}s " + str(e.stderr or "")[-2000:]
        finally:
            if lock:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
        row["seconds"] = round(time.time() - t0, 1)
        row["rc"] = rc
        (SMOKE / "logs" / f"{method}__{species}.log").write_text(" ".join(cmd) + "\n" + err)
        tail = " | ".join(l.strip() for l in err.strip().splitlines()[-4:])[-400:]
        if rc == 3:
            return {**row, "status": "skipped_by_design", "error": tail}
        if rc == 5:
            return {**row, "status": "infra_missing", "error": tail}
        if rc == -9:
            return {**row, "status": "failed_timeout", "error": tail}
        if rc != 0 or not out.exists():
            return {**row, "status": "failed_crash", "error": tail}
        pm = nib.load(out)
        if pm.shape[:3] != img.shape[:3] or not np.allclose(pm.affine, img.affine, atol=1e-3):
            return {**row, "status": "failed_grid",
                    "error": f"mask grid {pm.shape} differs from input {img.shape}"}
        pred = np.asanyarray(pm.dataobj) > 0.5
        nib.save(nib.Nifti1Image(pred.astype(np.uint8), img.affine),
                 SMOKE / "pred" / f"{method}__{species}.nii.gz")
    vv = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    data = np.asanyarray(img.dataobj).astype(np.float32)
    row["vox"] = int(pred.sum())
    row["vol_ml"] = round(pred.sum() * vv, 3)
    row["n_cc"] = int(ndimage.label(pred)[1]) if pred.any() else 0
    if pred.any() and (~pred).any():
        row["io_ratio"] = round(float(data[pred].mean() / max(data[~pred].mean(), 1e-6)), 2)
    if gt is not None:
        row["gt_vol_ml"] = round(gt.sum() * vv, 3)
        inter = np.logical_and(pred, gt).sum()
        row["dice"] = round(2.0 * inter / max(pred.sum() + gt.sum(), 1), 4)
    small = gt is not None and pred.sum() < 0.01 * gt.sum()
    row["status"] = "failed_empty" if (not pred.any() or small) else "ok"
    row["error"] = tail if row["status"] != "ok" else ""
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True)
    ap.add_argument("--species", default="all")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gpu", action="store_true")
    g.add_argument("--cpu", action="store_true")
    ap.add_argument("--timeout", type=int, default=0)
    a = ap.parse_args()
    reg = registry_defaults(a.method)
    gpu = a.gpu or (bool(reg.get("gpu")) and not a.cpu)
    timeout = a.timeout or int(reg.get("timeout", 3600))
    species = ([d.name for d in sorted(SMOKE.iterdir()) if (d / "image.nii.gz").exists()]
               if a.species == "all" else a.species.split(","))
    res = SMOKE / "smoke_results.tsv"
    for sp in species:
        row = run_one(a.method, sp, gpu, timeout)
        with open(res, "a", newline="") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
            if fh.tell() == 0:
                w.writeheader()
            w.writerow(row)
        print("\t".join(str(row.get(k, "")) for k in FIELDS), flush=True)


if __name__ == "__main__":
    main()
