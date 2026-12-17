"""Due-diligence: run a wrapper on the native image and overlay pred vs GT.

Confirms whether a low benchmark Dice reflects a genuinely bad predicted mask
(real method failure -> keep the number) or a good mask that is misaligned/
mis-scored (harness artifact -> fix it). Renders GT (green) and pred (red)
contours on the image so the failure mode is visible, not just a number.
"""
from __future__ import annotations

# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

M = Path("/N/scratch/atsubhas/brain-extraction-methods")


def dice(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    return float(2 * inter / denom) if denom else float("nan")


def main() -> None:
    method, image, gt_path, out_png = sys.argv[1:5]
    pred_path = Path(out_png).with_suffix(".pred.nii.gz")
    wrapper = M / "methods" / f"run_{method}.sh"
    proc = subprocess.run(
        ["bash", str(wrapper), image, str(pred_path)],
        capture_output=True, text=True, timeout=900, check=False,
    )
    img = nib.load(image)
    data = np.asanyarray(img.dataobj).astype(float)
    if data.ndim > 3:
        data = data[..., 0]
    gt = np.asanyarray(nib.load(gt_path).dataobj) > 0.5
    ok = proc.returncode == 0 and pred_path.exists()
    pred = (np.asanyarray(nib.load(pred_path).dataobj) > 0.5) if ok else np.zeros_like(gt)
    d = dice(pred, gt)
    pv, gv = int(pred.sum()), int(gt.sum())

    ctr = np.array(np.nonzero(gt)).mean(1).astype(int) if gt.any() else np.array(data.shape) // 2
    fig, ax = plt.subplots(1, 3, figsize=(13, 5))
    planes = [(data[ctr[0]], gt[ctr[0]], pred[ctr[0]], f"sag x={ctr[0]}"),
              (data[:, ctr[1]], gt[:, ctr[1]], pred[:, ctr[1]], f"cor y={ctr[1]}"),
              (data[:, :, ctr[2]], gt[:, :, ctr[2]], pred[:, :, ctr[2]], f"ax z={ctr[2]}")]
    for a, (im, g, p, t) in zip(ax, planes):
        a.imshow(np.rot90(im), cmap="gray")
        if g.any():
            a.contour(np.rot90(g), levels=[0.5], colors="lime", linewidths=1.1)
        if p.any():
            a.contour(np.rot90(p), levels=[0.5], colors="red", linewidths=1.1)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.suptitle(f"{method} | pred(red) vs GT(green) | dice={d:.3f} pred_vox={pv} gt_vox={gv} "
                 f"| rc={proc.returncode}", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_png, dpi=95, bbox_inches="tight")
    print(f"{method} {Path(image).name}: dice={d:.3f} pred_vox={pv} gt_vox={gv} rc={proc.returncode} -> {out_png}")
    if not ok:
        print("  wrapper stderr tail:", proc.stderr[-300:])


if __name__ == "__main__":
    main()
