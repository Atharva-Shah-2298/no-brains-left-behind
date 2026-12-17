"""Review-grade analyses from the existing canonical sweep (no new inference):
  1. Multi-metric + bootstrap 95% CIs + Cohen's d effect size (vs best)
  2. Ranking stability under subject bootstrapping (P(top-1), mean rank, Kendall's tau)
  3. Runtime (median seconds) -> accuracy-vs-compute Pareto
  4. Site/scanner generalization gap (CC359 vendor x field-strength)
  5. Demographic fairness gap (CC359 sex; age bins)
  6. Lifespan robustness (SynthStrip infant vs adult; CC359 adult age trend)
  7. Downstream proxy: intracranial-volume error |pred-gt|/gt
CC359 metadata parsed from subject_id: CC359_CC<id>_<vendor>_<field>_<age>_<sex>.
Writes results/review_*.csv.
"""
import csv, glob, os, re
from collections import defaultdict
import numpy as np

BENCH = "/home/athshah/mammalian-brain-extraction-review/benchmark"
RAW = f"{BENCH}/results/raw"; MAN = f"{BENCH}/results/human_subjects.tsv"
OUT = f"{BENCH}/results"
T1_ONLY = {"evac", "robex", "fs_watershed", "ants", "deepbet"}
STRUCT = {"T1w", "T2w", "PDw", "FLAIR"}
PURE_T1_DS = {"NFBS", "CC359", "LPBA40", "Mindboggle101"}  # every method ran these
ap = lambda m, mod: (mod == "T1w") if m in T1_ONLY else mod in STRUCT
rng = np.random.default_rng(12345)

meta = {r["subject_id"]: r for r in csv.DictReader(open(MAN, newline=""), delimiter="\t")}

# load canonical cell -> dict of metrics
cell = {}  # (method,subject) -> {dice,hd95,assd,sens,spec,pv,gv,sec}
for p in glob.glob(f"{RAW}/*.csv"):
    b = os.path.basename(p)[:-4]
    if "__" not in b: continue
    m, s = b.split("__", 1)
    if s not in meta: continue
    rows = list(csv.DictReader(open(p)))
    c = [x for x in rows if x.get("orientation") == "axis_00"] or rows[:1]
    if not c: continue
    r = c[0]
    try:
        if float(r.get("ok", 0)) != 1.0: continue
        cell[(m, s)] = dict(dice=float(r["dice"]), hd95=float(r["hd95_mm"]), assd=float(r["assd_mm"]),
                            sens=float(r["sensitivity"]), spec=float(r["specificity"]),
                            pv=float(r["pred_voxels"]), gv=float(r["gt_voxels"]), sec=float(r["seconds"]))
    except Exception:
        pass

methods = sorted({m for (m, s) in cell})


def boot_ci(vals, n=2000):
    vals = np.array([v for v in vals if np.isfinite(v)])
    if len(vals) < 3: return (np.nan, np.nan, np.nan)
    means = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(n)]
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------- 1. multi-metric + CIs + effect size ----------
def indomain(m):
    return [(m, s) for (mm, s) in cell if mm == m and ap(m, meta[s].get("modality", "T1w"))]
dice_by = {m: [cell[k]["dice"] for k in indomain(m)] for m in methods}
order = sorted(methods, key=lambda m: -np.median(dice_by[m]))
best = order[0]
# common pure-T1 subject set for paired effect size
common = set.intersection(*[{s for (mm, s) in cell if mm == m and meta[s]["dataset"] in PURE_T1_DS} for m in methods])
common = sorted(common)
def cohens_d(a, b):
    a, b = np.array(a), np.array(b); d = a - b
    return float(d.mean() / (d.std(ddof=1) + 1e-9))
rows1 = [["method", "n", "dice_mean", "dice_lo", "dice_hi", "hd95_med", "assd_med", "d_vs_best"]]
print(f"=== 1. Multi-metric + bootstrap 95pct CI + Cohen d (vs {best}) ===")
print(f"{'method':<13}{'Dice[95% CI]':>26}{'HD95':>7}{'d_vs_best':>10}")
for m in order:
    mu, lo, hi = boot_ci(dice_by[m])
    hd = np.median([cell[k]["hd95"] for k in indomain(m) if np.isfinite(cell[k]["hd95"])])
    asd = np.median([cell[k]["assd"] for k in indomain(m) if np.isfinite(cell[k]["assd"])])
    da = [cell[(m, s)]["dice"] for s in common]; db = [cell[(best, s)]["dice"] for s in common]
    d = cohens_d(da, db) if m != best else 0.0
    print(f"{m:<13}{f'{mu:.3f} [{lo:.3f},{hi:.3f}]':>26}{hd:>7.2f}{d:>10.2f}")
    rows1.append([m, len(dice_by[m]), f"{mu:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{hd:.2f}", f"{asd:.2f}", f"{d:.3f}"])
csv.writer(open(f"{OUT}/review_multimetric_ci.csv", "w", newline="")).writerows(rows1)

# ---------- 2. ranking stability (bootstrap subjects on common pure-T1 set) ----------
from scipy.stats import kendalltau
full_rank = sorted(methods, key=lambda m: -np.mean([cell[(m, s)]["dice"] for s in common]))
rank_pos = {m: [] for m in methods}; top1 = defaultdict(int)
for _ in range(2000):
    bs = rng.choice(common, len(common), replace=True)
    sc = {m: np.mean([cell[(m, s)]["dice"] for s in bs]) for m in methods}
    rk = sorted(methods, key=lambda m: -sc[m])
    for i, m in enumerate(rk): rank_pos[m].append(i + 1)
    top1[rk[0]] += 1
taus = []
for _ in range(500):
    bs = rng.choice(common, len(common), replace=True)
    sc = {m: np.mean([cell[(m, s)]["dice"] for s in bs]) for m in methods}
    rk = sorted(methods, key=lambda m: -sc[m])
    taus.append(kendalltau([full_rank.index(m) for m in methods], [rk.index(m) for m in methods])[0])
print(f"\n=== 2. Ranking stability (bootstrap, common pure-T1 n={len(common)}) ===")
print(f"mean Kendall tau vs full-data ranking: {np.mean(taus):.3f}  (1.0 = perfectly stable)")
print(f"{'method':<13}{'meanRank':>9}{'rankCI':>12}{'P(top1)':>9}")
rows2 = [["method", "mean_rank", "rank_lo", "rank_hi", "p_top1"]]
for m in full_rank:
    rp = rank_pos[m]; lo, hi = np.percentile(rp, [2.5, 97.5])
    print(f"{m:<13}{np.mean(rp):>9.1f}{f'[{lo:.0f},{hi:.0f}]':>12}{top1[m]/2000:>9.2f}")
    rows2.append([m, f"{np.mean(rp):.2f}", int(lo), int(hi), f"{top1[m]/2000:.3f}"])
csv.writer(open(f"{OUT}/review_ranking_stability.csv", "w", newline="")).writerows(rows2)

# ---------- 3. runtime ----------
print("\n=== 3. Runtime (median s/volume, in-domain) ===")
rows3 = [["method", "median_s", "dice_mean"]]
for m in order:
    secs = np.median([cell[k]["sec"] for k in indomain(m)])
    print(f"{m:<13}{secs:>8.1f}s   Dice {np.median(dice_by[m]):.3f}")
    rows3.append([m, f"{secs:.2f}", f"{np.median(dice_by[m]):.4f}"])
csv.writer(open(f"{OUT}/review_runtime.csv", "w", newline="")).writerows(rows3)

# ---------- CC359 metadata parse ----------
cc = re.compile(r"CC359_CC\d+_(\w+?)_(\d+)_(\d+)_([MF])")
def cc_meta(s):
    m = cc.match(s); return (m.group(1), m.group(2), int(m.group(3)), m.group(4)) if m else None

# ---------- 4. site/vendor gap ----------
print("\n=== 4. Site/scanner generalization gap (CC359 vendor x field) ===")
rows4 = [["method", "best_group", "worst_group", "gap_dice"]]
print(f"{'method':<13}{'gap':>7}  (max-min Dice across 6 vendor x field groups)")
for m in methods:
    grp = defaultdict(list)
    for (mm, s) in cell:
        if mm == m and s.startswith("CC359_") and cc_meta(s):
            v, f, a, sx = cc_meta(s); grp[f"{v}{f}"].append(cell[(mm, s)]["dice"])
    if len(grp) < 2: continue
    gm = {g: np.mean(v) for g, v in grp.items()}
    bg, wg = max(gm, key=gm.get), min(gm, key=gm.get)
    print(f"{m:<13}{gm[bg]-gm[wg]:>7.3f}  best {bg}={gm[bg]:.3f} worst {wg}={gm[wg]:.3f}")
    rows4.append([m, f"{bg}:{gm[bg]:.3f}", f"{wg}:{gm[wg]:.3f}", f"{gm[bg]-gm[wg]:.4f}"])
csv.writer(open(f"{OUT}/review_site_gap.csv", "w", newline="")).writerows(rows4)

# ---------- 5. fairness (sex; age bins) ----------
print("\n=== 5. Fairness gap (CC359 sex; age bins) ===")
rows5 = [["method", "dice_M", "dice_F", "sex_gap", "age_lt45", "age_45_60", "age_gt60"]]
print(f"{'method':<13}{'M':>7}{'F':>7}{'sexgap':>8}{'<45':>7}{'45-60':>7}{'>60':>7}")
for m in methods:
    bysex = defaultdict(list); byage = defaultdict(list)
    for (mm, s) in cell:
        if mm == m and s.startswith("CC359_") and cc_meta(s):
            v, f, a, sx = cc_meta(s); bysex[sx].append(cell[(mm, s)]["dice"])
            byage["<45" if a < 45 else "45-60" if a <= 60 else ">60"].append(cell[(mm, s)]["dice"])
    if not bysex.get("M") or not bysex.get("F"): continue
    dm, df = np.mean(bysex["M"]), np.mean(bysex["F"])
    ab = {k: (np.mean(byage[k]) if byage[k] else np.nan) for k in ("<45", "45-60", ">60")}
    print(f"{m:<13}{dm:>7.3f}{df:>7.3f}{abs(dm-df):>8.3f}{ab['<45']:>7.3f}{ab['45-60']:>7.3f}{ab['>60']:>7.3f}")
    rows5.append([m, f"{dm:.4f}", f"{df:.4f}", f"{abs(dm-df):.4f}", f"{ab['<45']:.4f}", f"{ab['45-60']:.4f}", f"{ab['>60']:.4f}"])
csv.writer(open(f"{OUT}/review_fairness.csv", "w", newline="")).writerows(rows5)

# ---------- 6. lifespan (SynthStrip infant vs adult) ----------
print("\n=== 6. Lifespan: infant (SynthStrip) vs adult Dice ===")
rows6 = [["method", "dice_infant", "dice_adult", "infant_drop"]]
for m in methods:
    inf = [cell[(mm, s)]["dice"] for (mm, s) in cell if mm == m and "infant" in s.lower()]
    adu = [cell[(mm, s)]["dice"] for (mm, s) in cell if mm == m and meta[s]["dataset"] in PURE_T1_DS]
    if not inf: continue
    print(f"{m:<13} infant {np.mean(inf):.3f} (n={len(inf)})  adult {np.mean(adu):.3f}  drop {np.mean(adu)-np.mean(inf):+.3f}")
    rows6.append([m, f"{np.mean(inf):.4f}", f"{np.mean(adu):.4f}", f"{np.mean(adu)-np.mean(inf):.4f}"])
csv.writer(open(f"{OUT}/review_lifespan.csv", "w", newline="")).writerows(rows6)

# ---------- 7. downstream: intracranial volume error ----------
print("\n=== 7. Downstream proxy: |pred-gt| brain-volume error (%) ===")
rows7 = [["method", "vol_err_pct_median"]]
for m in order:
    ve = [abs(cell[k]["pv"] - cell[k]["gv"]) / cell[k]["gv"] * 100 for k in indomain(m) if cell[k]["gv"] > 0]
    print(f"{m:<13}{np.median(ve):>7.1f}%")
    rows7.append([m, f"{np.median(ve):.2f}"])
csv.writer(open(f"{OUT}/review_volume_error.csv", "w", newline="")).writerows(rows7)

# ---------- 8. pathology (TCGA tumor) vs healthy ----------
tcga = {m: [cell[(mm, s)]["dice"] for (mm, s) in cell if mm == m and meta[s]["dataset"] == "TCGA"] for m in methods}
if any(tcga.values()):
    print("\n=== 8. Pathology robustness: TCGA tumor vs healthy adult Dice ===")
    rows8 = [["method", "dice_tumor", "n_tumor", "dice_healthy", "pathology_drop"]]
    for m in order:
        tv = tcga.get(m, [])
        if not tv: continue
        hv = [cell[(m, s)]["dice"] for s in common]
        print(f"{m:<13} tumor {np.mean(tv):.3f} (n={len(tv)})  healthy {np.mean(hv):.3f}  drop {np.mean(hv)-np.mean(tv):+.3f}")
        rows8.append([m, f"{np.mean(tv):.4f}", len(tv), f"{np.mean(hv):.4f}", f"{np.mean(hv)-np.mean(tv):.4f}"])
    csv.writer(open(f"{OUT}/review_pathology.csv", "w", newline="")).writerows(rows8)

print("\nwrote review_*.csv to", OUT)
