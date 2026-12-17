"""Tiny end-to-end test of evaluate.py: real battery on a synthetic volume + resume guard.

Builds a small NIfTI image + GT and a trivial wrapper that just thresholds the input, runs
evaluate.main() with a small --so3, checks the CSV has 48+so3+1 rows, then re-runs with
--resume and confirms the cell is skipped (mtime unchanged).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

HARNESS = Path("/N/scratch/atsubhas/brain-extraction-methods/harness")
sys.path.insert(0, str(HARNESS))
import evaluate as ev  # noqa: E402

ROOT = Path("/N/scratch/atsubhas/brain-extraction-methods/results_synthtest/eval")
ROOT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    # Synthetic 24^3 volume with a spherical "brain".
    shape = (24, 24, 24)
    zz, yy, xx = np.mgrid[0:24, 0:24, 0:24]
    r = np.sqrt((zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2)
    brain = (r < 8).astype(np.float32)
    img = nib.Nifti1Image(brain * 100.0, np.eye(4))
    gt = nib.Nifti1Image((brain > 0.5).astype(np.uint8), np.eye(4))
    img_path = ROOT / "sub-01_T1w.nii.gz"
    gt_path = ROOT / "sub-01_mask.nii.gz"
    nib.save(img, img_path)
    nib.save(gt, gt_path)

    # Trivial wrapper: threshold input > 50 -> mask (recovers the sphere exactly).
    wrapper = ROOT / "run_thresh.sh"
    wrapper.write_text(
        "#!/bin/bash\nset -e\n"
        f"{sys.executable} - \"$1\" \"$2\" <<'PY'\n"
        "import sys, numpy as np, nibabel as nib\n"
        "im = nib.load(sys.argv[1]); d = np.asanyarray(im.dataobj)\n"
        "m = (d > 50).astype(np.uint8)\n"
        "nib.save(nib.Nifti1Image(m, im.affine, im.header), sys.argv[2])\n"
        "PY\n"
    )
    wrapper.chmod(0o755)

    out_csv = ROOT / "thresh__phantom__sub-01.csv"
    if out_csv.exists():
        out_csv.unlink()

    argv = [
        "evaluate.py", "--method", "thresh", "--wrapper", str(wrapper),
        "--image", str(img_path), "--gt", str(gt_path), "--species", "phantom",
        "--gt-tier", "manual", "--out", str(out_csv), "--so3", "3", "--seed", "1",
        "--timeout", "120",
    ]
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {msg}")
        ok = ok and cond

    sys.argv = argv
    ev.main()
    check(out_csv.exists(), "evaluate wrote per-cell CSV")
    import csv as _csv
    with out_csv.open() as fh:
        n = sum(1 for _ in _csv.DictReader(fh))
    expected = ev.expected_orientation_count(3)
    check(n == expected, f"CSV has expected {expected} orientation rows (got {n})")

    # Resume: re-run, mtime must not change.
    mtime = out_csv.stat().st_mtime
    time.sleep(1.1)
    sys.argv = argv  # resume is default
    ev.main()
    check(abs(out_csv.stat().st_mtime - mtime) < 1e-6, "resume skipped complete CSV (mtime unchanged)")

    # Truncate -> resume must recompute.
    lines = out_csv.read_text().splitlines()
    out_csv.write_text("\n".join(lines[: len(lines) // 2]) + "\n")
    check(not ev.csv_is_complete(out_csv, expected), "truncated CSV detected as incomplete")
    sys.argv = argv
    ev.main()
    with out_csv.open() as fh:
        n2 = sum(1 for _ in _csv.DictReader(fh))
    check(n2 == expected, "resume recomputed truncated CSV back to full row count")

    print("EVAL_ALL_PASS" if ok else "EVAL_SOME_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
