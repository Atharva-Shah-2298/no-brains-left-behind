"""Mindboggle-101 GT-convention sensitivity (task 2.9), without re-running any method.

The canonical raw CSVs were scored against the RE-DERIVED masks (brainmask.nii.gz, written by
rederive_mindboggle.py on 2026-08-22 00:09; raw MB CSVs are timestamped 00:11-02:20 the same day).
Predicted masks were not persisted, so per-method Dice against the TIGHT masks cannot be recomputed.
What can be done exactly:
  1. convention shift itself: Dice(tight, re-derived), |R|/|T|, fraction of T inside R, per subject;
  2. for every method x subject, sharp bounds on Dice vs tight from the stored Dice vs re-derived:
     with I_R = |P∩R| = Dice_R(|P|+|R|)/2 and T ⊆ R (checked; T\\R voxels counted as slack),
       |P∩T| ∈ [max(0, I_R - |R\\T|), min(I_R + |T\\R|, |T|, |P|)]
     -> Dice_T ∈ [2·lo/(|P|+|T|), 2·hi/(|P|+|T|)].
Masks are read from a local copy (~/bex_data/human/Mindboggle101, copied from quartz
/N/project/grg_data/data/skullstripping_datasets/Mindboggle101).
Writes results/mindboggle_convention_v2.csv (per subject) and mindboggle_sensitivity_v2.csv (per method).
"""
import csv, glob, os, argparse
from collections import defaultdict
import numpy as np, nibabel as nib

BENCH = "/home/athshah/mammalian-brain-extraction-review/benchmark"
ap = argparse.ArgumentParser()
ap.add_argument("--bench", default=BENCH)
ap.add_argument("--mb", default=os.path.expanduser("~/bex_data/human/Mindboggle101"))
a = ap.parse_args()
OUT = f"{a.bench}/results"

subj = {}
for d in sorted(glob.glob(f"{a.mb}/*_volumes/*/")):
    R, T = os.path.join(d, "brainmask.nii.gz"), os.path.join(d, "brainmask_tight.nii.gz")
    if not (os.path.exists(R) and os.path.exists(T)): continue
    ri, ti = nib.load(R), nib.load(T)
    same_grid = ri.shape == ti.shape and np.allclose(ri.affine, ti.affine, atol=1e-4)
    r = np.asanyarray(ri.dataobj) > 0; t = np.asanyarray(ti.dataobj) > 0
    inter = int((r & t).sum())
    subj["MB_" + os.path.basename(d.rstrip("/"))] = dict(
        same_grid=same_grid, R=int(r.sum()), T=int(t.sum()), RnT=inter, R_minus_T=int(r.sum()) - inter,
        T_minus_R=int(t.sum()) - inter, dice_TR=2 * inter / (r.sum() + t.sum()),
        vox_ml=float(np.prod(ri.header.get_zooms()[:3])) / 1000)

with open(f"{OUT}/mindboggle_convention_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subject", "same_grid_affine", "rederived_vox", "tight_vox", "rederived_over_tight",
                "tight_inside_rederived_frac", "dice_tight_vs_rederived", "rederived_ml", "tight_ml"])
    for s, v in sorted(subj.items()):
        w.writerow([s, int(v["same_grid"]), v["R"], v["T"], f"{v['R'] / v['T']:.4f}", f"{v['RnT'] / v['T']:.4f}",
                    f"{v['dice_TR']:.4f}", f"{v['R'] * v['vox_ml']:.1f}", f"{v['T'] * v['vox_ml']:.1f}"])

per = defaultdict(lambda: defaultdict(list)); gt_mismatch = 0
for p in glob.glob(f"{OUT}/raw/*__MB_*.csv"):
    m, s = os.path.basename(p)[:-4].split("__", 1)
    m = {"brainchop": "mindgrab"}.get(m, m)  # raw id brainchop = MindGrab (brainchop --skull-strip)
    if s not in subj: continue
    try:
        rows = list(csv.DictReader(open(p)))
        r = ([x for x in rows if x.get("orientation") == "axis_00"] or rows[:1])[0]
        if float(r["ok"]) != 1: continue
        dR, P, G = float(r["dice"]), float(r["pred_voxels"]), float(r["gt_voxels"])
    except Exception:
        continue
    v = subj[s]
    if abs(G - v["R"]) > 0.001 * v["R"]: gt_mismatch += 1; continue  # scored against a different grid/mask
    IR = dR * (P + v["R"]) / 2
    lo = max(0.0, IR - v["R_minus_T"]); hi = min(IR + v["T_minus_R"], v["T"], P)
    per[m]["dice_R"].append(dR); per[m]["lo"].append(2 * lo / (P + v["T"])); per[m]["hi"].append(2 * hi / (P + v["T"]))
    per[m]["ratio_T"].append(P / v["T"]); per[m]["ratio_R"].append(P / v["R"])

with open(f"{OUT}/mindboggle_sensitivity_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "n", "dice_rederived_median", "dice_rederived_mean", "dice_tight_lower_bound_mean",
                "dice_tight_upper_bound_mean", "dice_tight_upper_bound_median", "pred_over_tight_median",
                "pred_over_rederived_median", "max_shift_rederived_minus_tight_lb_mean"])
    for m in sorted(per):
        d = per[m]
        w.writerow([m, len(d["dice_R"]), f"{np.median(d['dice_R']):.4f}", f"{np.mean(d['dice_R']):.4f}",
                    f"{np.mean(d['lo']):.4f}", f"{np.mean(d['hi']):.4f}", f"{np.median(d['hi']):.4f}",
                    f"{np.median(d['ratio_T']):.3f}", f"{np.median(d['ratio_R']):.3f}",
                    f"{np.mean(d['dice_R']) - np.mean(d['lo']):.4f}"])
dt = [v["dice_TR"] for v in subj.values()]; rr = [v["R"] / v["T"] for v in subj.values()]
print(f"subjects with both masks: {len(subj)}; grid mismatches T vs R: {sum(not v['same_grid'] for v in subj.values())}")
print(f"Dice(tight, rederived) median {np.median(dt):.4f} [{min(dt):.4f}-{max(dt):.4f}]; R/T median {np.median(rr):.3f}")
print(f"tight-inside-rederived frac min {min(v['RnT'] / v['T'] for v in subj.values()):.4f}; gt_voxels!=|R| cells: {gt_mismatch}")
