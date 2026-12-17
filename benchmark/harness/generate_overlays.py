"""Regenerate the predicted mask + overlay for one (method, subject) cell at its
BEST orientation (the one with the highest Dice in that cell's scored CSV).

The sweep discarded prediction masks (kept only Dice), so this re-runs the method
at exactly the best-scoring orientation, maps the mask back to canonical space, and
writes both the mask .nii.gz and an overlay PNG (MRI grayscale + method mask in red
+ ground-truth in green). Everything is written to scratch; nothing is transferred.

Usage:
    generate_overlays.py <method> <image> <gt> <cell_csv> <species> <out_png> <out_mask>
"""
from __future__ import annotations

# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

M = "/N/scratch/atsubhas/brain-extraction-methods"


def _dice(a, b):
    """Dice of the two boolean volumes actually being rendered."""
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")
sys.path.insert(0, f"{M}/harness")
import orient  # noqa: E402

SEED, N_SO3 = 12345, 24


def best_orientation(cell_csv: str):
    rows = list(csv.DictReader(open(cell_csv)))
    scored = [r for r in rows if r.get("dice") not in (None, "", "nan", "NaN")]
    if not scored:
        return None, float("nan")
    best = max(scored, key=lambda r: float(r["dice"]))
    return best.get("orientation"), float(best["dice"])


def variant_for(img, label: str):
    """Rebuild the (reoriented image, inverse-map) for a given orientation label."""
    if label and label.startswith("axis_"):
        idx = int(label.split("_")[1])
        ornt = list(orient.all_axis_orientations())[idx]
        return orient.reorient_axis(img, ornt)
    if label and label.startswith("so3_"):
        angle = float(label[len("so3_"):-len("deg")])
        for a, rot in orient.sampled_so3_rotations(seed=SEED, n=N_SO3):
            if abs(a - angle) < 0.05:
                return orient.reorient_so3(img, rot, order=1)
    return img, (lambda x: x)  # fallback: canonical


def render(mri, pred, gt, title, out_png, failed=False):
    ref = gt if gt.any() else pred
    ctr = np.array(np.nonzero(ref)).mean(1).astype(int) if ref.any() else np.array(mri.shape) // 2
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    planes = [(mri[ctr[0]], gt[ctr[0]], pred[ctr[0]]),
              (mri[:, ctr[1]], gt[:, ctr[1]], pred[:, ctr[1]]),
              (mri[:, :, ctr[2]], gt[:, :, ctr[2]], pred[:, :, ctr[2]])]
    for a, (im, g, p) in zip(ax, planes):
        a.imshow(np.rot90(im), cmap="gray")
        if g.any():
            a.contour(np.rot90(g), levels=[0.5], colors="lime", linewidths=1.0)
        if p.any():
            a.contour(np.rot90(p), levels=[0.5], colors="red", linewidths=1.0)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title, fontsize=11, color=("#d62728" if failed else "black"),
                 fontweight=("bold" if failed else "normal"))
    if failed:
        # Unmissable red frame so a GT-only render can never be mistaken for a good result.
        for spine_ax in ax:
            for s in spine_ax.spines.values():
                s.set_visible(True); s.set_color("#d62728"); s.set_linewidth(3)
            spine_ax.set_xticks([]); spine_ax.set_yticks([])
        fig.patch.set_edgecolor("#d62728"); fig.patch.set_linewidth(6)
    plt.tight_layout()
    plt.savefig(out_png, dpi=90, bbox_inches="tight",
                facecolor=("#ffecec" if failed else "white"))
    plt.close(fig)


def main() -> None:
    method, image, gt_path, cell_csv, species, out_png, out_mask = sys.argv[1:8]
    img = nib.load(image)
    mri = np.asanyarray(img.dataobj).astype(float)
    if mri.ndim > 3:
        mri = mri[..., 0]
    gt = np.asanyarray(nib.load(gt_path).dataobj) > 0.5
    label, dice = best_orientation(cell_csv)
    v_img, inv = variant_for(img, label)
    pred = np.zeros(gt.shape, bool)
    rerun_status = "ok"
    with tempfile.TemporaryDirectory() as td:
        inp, outp = Path(td) / "in.nii.gz", Path(td) / "mask.nii.gz"
        nib.save(v_img, inp)
        env = dict(os.environ, BEX_SPECIES=species)
        try:
            proc = subprocess.run(["bash", f"{M}/methods/run_{method}.sh", str(inp), str(outp)],
                                  capture_output=True, text=True, timeout=1800, check=False, env=env)
            if proc.returncode == 0 and outp.exists():
                pred = inv(np.asanyarray(nib.load(outp).dataobj) > 0.5)
                if pred.sum() == 0:
                    rerun_status = "empty_mask"
            else:
                rerun_status = f"failed_rc{proc.returncode}"
        except subprocess.TimeoutExpired:
            rerun_status = "timeout"
        except Exception as exc:  # noqa: BLE001
            rerun_status = f"error_{type(exc).__name__}"
    Path(out_mask).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(pred.astype(np.uint8), img.affine), out_mask)
    # The overlay must never show a clean picture with a good number when the method
    # actually produced nothing. Recompute Dice from the mask WE ARE ABOUT TO DRAW, so
    # the picture and its label can never disagree, and shout if there is no mask.
    shown = _dice(pred, gt)
    ok = rerun_status == "ok" and pred.sum() > 0
    if ok:
        title = (f"{method} | {species} | best-orient {label} | Dice(shown)={shown:.3f}"
                 f" | mask(red) vs GT(green)")
        if dice == dice and abs(shown - dice) > 0.02:
            title += f"\n!! DISAGREES WITH SCORED Dice={dice:.3f} (delta={abs(shown-dice):.3f}) - do not trust"
    else:
        title = (f"!! {method} | {species} | NO MASK PRODUCED ({rerun_status}) - "
                 f"nothing red is drawn; green is ground truth only.\n"
                 f"Scored best-orientation Dice was {dice:.3f}" if dice == dice else
                 f"!! {method} | {species} | NO MASK PRODUCED ({rerun_status})")
    render(mri, pred, gt, title, out_png, failed=not ok)
    print(f"{method} {species}: best={label} scored={dice:.3f} shown={shown:.3f} "
          f"pred_vox={int(pred.sum())} status={rerun_status} -> {out_png}")


if __name__ == "__main__":
    main()
