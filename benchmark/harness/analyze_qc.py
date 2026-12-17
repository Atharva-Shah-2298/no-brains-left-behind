"""Analyze the human QC decisions (bex_qc_all.csv) against Dice / dataset / modality.

Goal: separate genuine METHOD failures from GROUND-TRUTH / data problems. A dataset (or
modality) that is flagged 'bug' at a high rate ACROSS all methods points at the GT, not
the methods; bugs concentrated in one method point at that method.
"""
import csv, glob, os, sys
from collections import defaultdict
import numpy as np

BENCH = "/home/athshah/mammalian-brain-extraction-review/benchmark"
RAW = f"{BENCH}/results/raw"
MAN = f"{BENCH}/results/human_subjects.tsv"
QCF = sys.argv[1] if len(sys.argv) > 1 else "/home/athshah/mammalian-brain-extraction-review/benchmark/results/qc_decisions_human.csv"

meta = {r["subject_id"]: r for r in csv.DictReader(open(MAN, newline=""), delimiter="\t")}
dice = {}
for p in glob.glob(f"{RAW}/*.csv"):
    b = os.path.basename(p)[:-4]
    if "__" not in b:
        continue
    rows = list(csv.DictReader(open(p)))
    c = [x for x in rows if x.get("orientation") == "axis_00"] or rows[:1]
    if c:
        try: dice[b] = float(c[0]["dice"])
        except Exception: pass

qc = [r for r in csv.DictReader(open(QCF)) if r.get("decision") in ("good", "bug")]  # drop skip/blank
for r in qc:
    sub = r["subject"]
    r["dataset"] = meta.get(sub, {}).get("dataset", "?")
    r["modality"] = meta.get(sub, {}).get("modality", "?")
    r["dice"] = dice.get(r["id"], float("nan"))
n = len(qc); nbug = sum(r["decision"] == "bug" for r in qc)
print(f"QC'd (good+bug): {n}   bug={nbug} ({100*nbug/n:.0f}%)   good={n-nbug}\n")


def rate_table(key, title):
    g = defaultdict(lambda: [0, 0])  # key -> [bug, total]
    for r in qc:
        g[r[key]][0] += r["decision"] == "bug"; g[r[key]][1] += 1
    print(f"=== bug rate by {title} ===")
    print(f"{title:<14}{'bug':>5}{'tot':>5}{'rate':>7}{'mean_dice_bug':>14}{'mean_dice_good':>15}")
    for k in sorted(g, key=lambda k: -g[k][0] / g[k][1]):
        bug, tot = g[k]
        db = [r["dice"] for r in qc if r[key] == k and r["decision"] == "bug" and r["dice"] == r["dice"]]
        dg = [r["dice"] for r in qc if r[key] == k and r["decision"] == "good" and r["dice"] == r["dice"]]
        print(f"{str(k):<14}{bug:>5}{tot:>5}{100*bug/tot:>6.0f}%"
              f"{(np.mean(db) if db else float('nan')):>14.3f}{(np.mean(dg) if dg else float('nan')):>15.3f}")
    print()


rate_table("method", "method")
rate_table("dataset", "dataset")
rate_table("modality", "modality")

# Dice-band bug rate: are bugs the low-Dice cells (real failures) or higher-Dice (metric lied)?
print("=== bug rate by Dice band ===")
bands = [(-0.01, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)]
for lo, hi in bands:
    sub = [r for r in qc if r["dice"] == r["dice"] and lo < r["dice"] <= hi]
    if not sub: continue
    b = sum(r["decision"] == "bug" for r in sub)
    print(f"  Dice ({lo:+.2f},{hi:.2f}]: {b}/{len(sub)} bug ({100*b/len(sub):.0f}%)")

# The scary quadrant: flagged GOOD but low Dice = GT problem (method fine, score wrong)
gt_suspect = [r for r in qc if r["decision"] == "good" and r["dice"] < 0.85]
# and flagged BUG but high Dice = metric lied / dura included
metric_lied = [r for r in qc if r["decision"] == "bug" and r["dice"] > 0.90]
print(f"\nGT-suspect (marked GOOD yet Dice<0.85 -> low score is the GT's fault, not the method): {len(gt_suspect)}")
print(f"Metric-lied (marked BUG yet Dice>0.90 -> looks fine to the metric but is wrong): {len(metric_lied)}")

# per (dataset x method) bug counts, wide
print("\n=== bug count: dataset x method ===")
methods = sorted({r["method"] for r in qc})
dsets = sorted({r["dataset"] for r in qc})
cell = defaultdict(lambda: [0, 0])
for r in qc:
    cell[(r["dataset"], r["method"])][0] += r["decision"] == "bug"
    cell[(r["dataset"], r["method"])][1] += 1
print(f"{'dataset':<14}" + "".join(f"{m[:8]:>9}" for m in methods))
for d in dsets:
    line = f"{d:<14}"
    for m in methods:
        b, t = cell.get((d, m), [0, 0])
        line += f"{(f'{b}/{t}' if t else '-'):>9}"
    print(line)

out = f"{BENCH}/results/qc_bug_analysis.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "method", "dataset", "modality", "decision", "dice"])
    for r in sorted(qc, key=lambda r: (r["decision"] != "bug", r["method"], r["dice"])):
        w.writerow([r["id"], r["method"], r["dataset"], r["modality"], r["decision"], f"{r['dice']:.4f}" if r["dice"] == r["dice"] else ""])
print(f"\n-> {out}")
