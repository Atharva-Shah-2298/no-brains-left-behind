"""Summarize the human canonical sweep from results/raw/*.csv.

Canonical Dice per (method, subject) = the identity-orientation row (axis_00). Joins
with the manifest for dataset / gt_tier / modality, then prints per-method overall and
per-dataset mean Dice. Also writes results/human_canonical_summary.csv.
"""
import csv, glob, os
from collections import defaultdict
import numpy as np

BENCH = "/home/athshah/mammalian-brain-extraction-review/benchmark"
RAW = f"{BENCH}/results/raw"
MAN = f"{BENCH}/results/human_subjects.tsv"

# Modality applicability for the HEADLINE Dice (off-label cells stay in raw/ as data):
#   T1_ONLY methods (paper validates T1w only)            -> scored on T1w only
#   broadly-applicable methods                            -> scored on structural (T1/T2/PD/FLAIR)
#   MRA / DWI / EPI / qT1                                 -> excluded from headline (stress panel)
# deepbet -> T1-only: Fisch 2024 title is "...T1-weighted MRI...", no multimodal claim.
T1_ONLY = {"evac", "robex", "fs_watershed", "ants", "deepbet"}
STRUCTURAL = {"T1w", "T2w", "PDw", "FLAIR"}
STRESS = {"MRA", "DWI", "EPI", "qT1"}


def applicable(method, modality):
    if method in T1_ONLY:
        return modality == "T1w"
    return modality in STRUCTURAL

meta = {}
with open(MAN) as f:
    for r in csv.DictReader(f, delimiter="\t"):
        meta[r["subject_id"]] = r

# cell -> canonical dice
cells = []  # (method, subject, dataset, gt_tier, modality, dice, ok)
stress = defaultdict(list)  # (method, modality) -> dice, for the MRA/DWI/EPI/qT1 panel
for path in glob.glob(f"{RAW}/*.csv"):
    base = os.path.basename(path)[:-4]
    if "__" not in base:
        continue
    method, subject = base.split("__", 1)
    if subject not in meta:
        continue
    try:
        rows = list(csv.DictReader(open(path)))
    except Exception:
        continue
    can = [x for x in rows if x.get("orientation") == "axis_00"] or rows[:1]
    if not can:
        continue
    row = can[0]
    ok = float(row.get("ok", 0)) == 1.0
    dice = float(row["dice"]) if row.get("dice") not in (None, "", "inf") else 0.0
    m = meta[subject]
    mod = m.get("modality", "T1w")
    if mod in STRESS and method not in T1_ONLY:
        stress[(method, mod)].append(dice)
    if not applicable(method, mod):
        continue  # off-label cell: kept in raw/ as data, excluded from headline
    cells.append((method, subject, m["dataset"], m["gt_tier"], mod, dice, ok))

# per-method overall
by_m = defaultdict(list)
by_md = defaultdict(list)
for method, subj, ds, tier, mod, dice, ok in cells:
    by_m[method].append(dice)
    by_md[(method, ds)].append(dice)

datasets = sorted({c[2] for c in cells})
print(f"\n{'method':<16}{'n':>5}{'mean':>8}{'median':>8}{'std':>7}   " +
      "  ".join(f"{d[:9]:>9}" for d in datasets))
for method in sorted(by_m, key=lambda k: -np.mean(by_m[k])):
    v = np.array(by_m[method])
    line = f"{method:<16}{len(v):>5}{v.mean():>8.3f}{np.median(v):>8.3f}{v.std():>7.3f}   "
    for d in datasets:
        vd = by_md.get((method, d))
        line += f"{(np.mean(vd) if vd else float('nan')):>9.3f}  " if vd else f"{'-':>9}  "
    print(line)

out = f"{BENCH}/results/human_canonical_summary.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "dataset", "n", "mean_dice", "median_dice", "std_dice"])
    for (method, ds), v in sorted(by_md.items()):
        a = np.array(v)
        w.writerow([method, ds, len(a), f"{a.mean():.4f}", f"{np.median(a):.4f}", f"{a.std():.4f}"])
print(f"\ncells: {len(cells)}  ->  {out}")

# stress panel: broad methods on non-structural modalities (not in headline)
smods = sorted({k[1] for k in stress})
if smods:
    print(f"\nSTRESS PANEL (off-headline) — broad methods on {', '.join(smods)}:")
    print(f"{'method':<14}" + "".join(f"{m:>9}" for m in smods))
    methods_s = sorted({k[0] for k in stress})
    for method in methods_s:
        line = f"{method:<14}"
        for mod in smods:
            v = stress.get((method, mod))
            line += f"{np.mean(v):>9.3f}" if v else f"{'-':>9}"
        print(line)
