"""PROTOCOL §7 circularity guard + GT-inheritance + fairness (v2 rules) + re-run inventory. NO new inference.

Input: results/human_cell_status_v2.csv (written by analyze_review_v2.py) and results/raw/*.csv (runtimes).
Guarded cells come from audit/CIRCULARITY_HUMAN.md §5.1 (proven/suspected), hard-coded in GUARD below.
Outputs (results/):
  human_rank_guarded_v2.csv           per dataset x view(unguarded|guarded): bootstrap rank distribution (Dice)
  human_rank_guarded_vs_unguarded_v2.csv  side-by-side rank per dataset (mean Dice and median HD95 ranks)
  human_stats_guarded_v2.csv          per dataset Friedman -> paired Wilcoxon (Holm) + Cliff's delta, clean methods only
  human_gt_inheritance_v2.csv         source-tool advantage on datasets whose GT it seeded
  human_fairness_v2.csv               CC359 sex / age gaps (median + bootstrap CI, MWU / Kruskal, Holm)
  human_rerun_inventory_v2.csv        per method: cells needing a re-run with masks saved + runtime estimate
Method label `mindgrab` = raw id `brainchop` (MindGrab, brainchop --skull-strip).
"""
import csv, glob, os, re, itertools, argparse
from collections import defaultdict
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, mannwhitneyu, kruskal, spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default="/home/athshah/mammalian-brain-extraction-review/benchmark")
ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args()
OUT = f"{a.bench}/results"; NB = a.nboot
rng = np.random.default_rng(12345)
ALIAS = {"brainchop": "mindgrab"}

# audit/CIRCULARITY_HUMAN.md §5.1 (proven + suspected). ANTs is low-coverage and never ranked, listed for completeness.
GUARD = {
    ("evac", "NFBS"): "proven: training set", ("evac", "CC359"): "proven: training set",
    ("mindgrab", "SynthStrip"): "proven: corpus label maps used for training/validation",
    ("synthstrip", "SynthStrip"): "proven(val)/suspected(test): developer corpus",
    ("robex", "CC359"): "proven: STAPLE input", ("robex", "SynthStrip"): "proven: majority-vote input",
    ("fsl_bet", "CC359"): "proven: STAPLE input", ("bet2", "CC359"): "proven: STAPLE input",
    ("fsl_bet", "SynthStrip"): "proven: majority-vote input", ("bet2", "SynthStrip"): "proven: majority-vote input",
    ("fsl_bet", "TCGA"): "proven: primary GT generator", ("bet2", "TCGA"): "proven: primary GT generator",
    ("fsl_bet", "LPBA40"): "suspected: GT seeded by BET then manually corrected",
    ("bet2", "LPBA40"): "suspected: GT seeded by BET then manually corrected",
    ("fs_watershed", "CC359"): "proven: STAPLE input (HWA)", ("fs_watershed", "SynthStrip"): "proven: majority-vote input",
    ("fs_watershed", "Mindboggle101"): "suspected: FreeSurfer recon-all derived GT",
    ("ants", "CC359"): "proven: STAPLE input", ("ants", "Mindboggle101"): "proven: 20/101 subjects in OASIS-30 template",
}
# datasets whose GT a tool seeded (GT-inheritance); training overlap (EVAC+, MindGrab, SynthStrip) is separate.
SEEDED = {"fsl_bet": {"CC359", "SynthStrip", "TCGA", "LPBA40"}, "bet2": {"CC359", "SynthStrip", "TCGA", "LPBA40"},
          "robex": {"CC359", "SynthStrip"}, "fs_watershed": {"CC359", "SynthStrip", "Mindboggle101"},
          "ants": {"CC359"}}
REF = "hdbet"  # clean on all six datasets (CIRCULARITY_HUMAN.md): paired reference to cancel dataset difficulty

F = lambda x: float(x) if x not in ("", None) else np.nan
cells = {}
for r in csv.DictReader(open(f"{OUT}/human_cell_status_v2.csv")):
    for k in ("dice", "hd95_mm", "itt_dice"): r[k] = F(r.get(k))
    cells[(r["method"], r["subject"])] = r
methods = sorted({m for m, _ in cells}); datasets = sorted({c["dataset"] for c in cells.values()})


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return ((x[:, None] > y[None, :]).sum() - (x[:, None] < y[None, :]).sum()) / (len(x) * len(y))


def coverage(m, ds):
    cs = [c for (mm, s), c in cells.items() if mm == m and c["dataset"] == ds and c["status"] != "skipped_by_design"]
    att = sum(c["status"] == "ok" or c["status"].startswith("failed") for c in cs)
    return att / len(cs) if cs else 0.0


def setup(ds, guarded):
    ms = [m for m in methods if coverage(m, ds) >= 0.9 and not (guarded and (m, ds) in GUARD)]
    subs = sorted(set.intersection(*[{s for (mm, s), c in cells.items() if mm == m and c["dataset"] == ds
                                      and c["status"] == "ok"} for m in ms])) if ms else []
    return ms, subs


rank_rows, side, srows = [], defaultdict(dict), []
for ds in datasets:
    for view in ("unguarded", "guarded"):
        ms, subs = setup(ds, view == "guarded")
        if len(ms) < 2 or len(subs) < 5: continue
        D = np.array([[cells[(m, s)]["dice"] for s in subs] for m in ms])
        H = np.array([[cells[(m, s)]["hd95_mm"] for s in subs] for m in ms])
        full_d = (-D.mean(1)).argsort().argsort() + 1; full_h = np.median(H, 1).argsort().argsort() + 1
        R = np.zeros((NB, len(ms)), int)
        for b in range(NB):
            idx = rng.integers(0, len(subs), len(subs)); R[b] = (-D[:, idx].mean(1)).argsort().argsort() + 1
        for i, m in enumerate(ms):
            r = R[:, i]
            rank_rows.append([ds, view, m, len(subs), len(ms), int(full_d[i]), f"{r.mean():.3f}", int(np.percentile(r, 2.5)),
                              int(np.percentile(r, 97.5)), f"{(r == 1).mean():.4f}", f"{D[i].mean():.4f}",
                              f"{np.median(D[i]):.4f}", f"{np.median(H[i]):.3f}"])
            side[(ds, m)][view] = (int(full_d[i]), int(full_h[i]), len(ms), len(subs))
        if view == "guarded" and len(ms) >= 3:
            for metric, X in (("dice", D), ("hd95_mm", H)):
                fr = friedmanchisquare(*X)
                srows.append([ds, metric, "friedman", "ALL", "", len(subs), len(ms), f"{fr.statistic:.4g}", f"{fr.pvalue:.4g}",
                              "", "", "", "", ";".join(ms)])
                tmp, ps = [], []
                for i, j in itertools.combinations(range(len(ms)), 2):
                    try: w = wilcoxon(X[i], X[j]); st, p = w.statistic, w.pvalue
                    except ValueError: st, p = 0.0, 1.0
                    ps.append(p); tmp.append([ds, metric, "wilcoxon", ms[i], ms[j], len(subs), 2, f"{st:.4g}", f"{p:.4g}", None,
                                              f"{cliffs(X[i], X[j]):.4f}", f"{np.median(X[i]):.4f}", f"{np.median(X[j]):.4f}", ""])
                for t, pa in zip(tmp, holm(np.array(ps))): t[9] = f"{pa:.4g}"
                srows += tmp
with open(f"{OUT}/human_rank_guarded_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "view", "method", "n_subjects", "n_methods", "rank_full_data", "mean_rank_boot", "rank_lo95",
                "rank_hi95", "p_top1", "dice_mean", "dice_median", "hd95_median"]); w.writerows(rank_rows)
with open(f"{OUT}/human_stats_guarded_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "metric", "test", "a", "b", "n_subjects", "n_methods", "stat", "p", "p_holm", "cliffs_delta",
                "median_a", "median_b", "methods"]); w.writerows(srows)
with open(f"{OUT}/human_rank_guarded_vs_unguarded_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "method", "guard", "dice_rank_unguarded", "dice_rank_guarded", "hd95_rank_unguarded",
                "hd95_rank_guarded", "n_methods_unguarded", "n_methods_guarded", "n_subj_unguarded", "n_subj_guarded"])
    for (ds, m), v in sorted(side.items()):
        u = v.get("unguarded", ("", "", "", "")); g = v.get("guarded", ("excluded", "excluded", "", ""))
        w.writerow([ds, m, GUARD.get((m, ds), ""), u[0], g[0], u[1], g[1], u[2], g[2], u[3], g[3]])

# ---------------- GT inheritance ----------------
def paired_delta(m, ds):
    out = []
    for (mm, s), c in cells.items():
        if mm == m and c["dataset"] == ds and c["modality"] == "T1w" and c["status"] == "ok":
            r = cells.get((REF, s))
            if r and r["status"] == "ok":
                out.append((c["dice"] - r["dice"], c["hd95_mm"] - r["hd95_mm"], c["dice"], c["hd95_mm"]))
    return np.array(out)


def boot_med(v):
    if len(v) < 3: return (np.nan, np.nan)
    b = np.median(v[rng.integers(0, len(v), (NB, len(v)))], 1); return np.percentile(b, 2.5), np.percentile(b, 97.5)


gi = []
for m, seeded in SEEDED.items():
    per = {}
    for ds in datasets:
        d = paired_delta(m, ds)
        if not len(d): continue
        per[ds] = d
        lo, hi = boot_med(d[:, 0])
        gi.append([m, ds, "seeded" if ds in seeded else "not_seeded", len(d), f"{np.median(d[:, 2]):.4f}",
                   f"{np.median(d[:, 3]):.3f}", f"{np.median(d[:, 0]):+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                   f"{np.median(d[:, 1]):+.3f}", "", ""])
    S = [per[d] for d in per if d in seeded]; U = [per[d] for d in per if d not in seeded]
    if S and U:
        s, u = np.concatenate(S), np.concatenate(U)
        p = mannwhitneyu(s[:, 0], u[:, 0]).pvalue
        gi.append([m, "+".join(sorted(d for d in per if d in seeded)) + " vs " + "+".join(sorted(d for d in per if d not in seeded)),
                   "SUMMARY seeded-minus-unseeded", f"{len(s)}/{len(u)}", "", "",
                   f"{np.median(s[:, 0]) - np.median(u[:, 0]):+.4f}", "", "",
                   f"{np.median(s[:, 1]) - np.median(u[:, 1]):+.3f}", f"{p:.4g}",
                   "positive dDice / negative dHD95 = source tool relatively closer to GT where it seeded it"])
with open(f"{OUT}/human_gt_inheritance_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "dataset", "gt_seeded_by_method", "n_paired_T1w", "dice_median", "hd95_median",
                f"delta_dice_vs_{REF}_median", "delta_dice_lo95", "delta_dice_hi95", f"delta_hd95_vs_{REF}_median",
                "mwu_p_seeded_vs_unseeded", "note"]); w.writerows(gi)

# ---------------- fairness (CC359) ----------------
cc = re.compile(r"CC359_CC\d+_(\w+?)_(\d+)_(\d+)_([MF])")
frows, ps_sex = [], []
for m in methods:
    g = []
    for (mm, s), c in cells.items():
        if mm == m and c["dataset"] == "CC359" and (c["status"] == "ok" or c["status"].startswith("failed")):
            x = cc.match(s)
            if x: g.append((x.group(4), int(x.group(3)), c["dice"] if c["status"] == "ok" else np.nan, c["itt_dice"]))
    if len(g) < 10: continue
    M = np.array([v[2] for v in g if v[0] == "M" and np.isfinite(v[2])]); Fm = np.array([v[2] for v in g if v[0] == "F" and np.isfinite(v[2])])
    if len(M) < 3 or len(Fm) < 3: continue
    gaps = [np.median(rng.choice(M, len(M))) - np.median(rng.choice(Fm, len(Fm))) for _ in range(NB)]
    p = mannwhitneyu(M, Fm).pvalue; ps_sex.append(p)
    ages = {k: np.array([v[2] for v in g if np.isfinite(v[2]) and f(v[1])]) for k, f in
            (("lt45", lambda a_: a_ < 45), ("45_60", lambda a_: 45 <= a_ <= 60), ("gt60", lambda a_: a_ > 60))}
    kw = kruskal(*[v for v in ages.values() if len(v) >= 3]).pvalue
    rho = spearmanr([v[1] for v in g if np.isfinite(v[2])], [v[2] for v in g if np.isfinite(v[2])])
    frows.append([m, GUARD.get((m, "CC359"), ""), len(M), len(Fm), f"{np.median(M):.4f}", f"{np.median(Fm):.4f}",
                  f"{np.median(M) - np.median(Fm):+.4f}", f"{np.percentile(gaps, 2.5):+.4f}", f"{np.percentile(gaps, 97.5):+.4f}",
                  f"{p:.4g}", None] + [f"{np.median(v):.4f}" if len(v) else "" for v in ages.values()] +
                 [len(v) for v in ages.values()] + [f"{max(np.median(v) for v in ages.values() if len(v)) - min(np.median(v) for v in ages.values() if len(v)):.4f}",
                  f"{kw:.4g}", f"{rho.correlation:+.3f}", f"{rho.pvalue:.4g}"])
for r, pa in zip(frows, holm(np.array(ps_sex))): r[10] = f"{pa:.4g}"
with open(f"{OUT}/human_fairness_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "circularity_guard_cc359", "n_M", "n_F", "dice_median_M", "dice_median_F", "sex_gap_median",
                "sex_gap_lo95", "sex_gap_hi95", "mwu_p", "mwu_p_holm", "dice_median_lt45", "dice_median_45_60",
                "dice_median_gt60", "n_lt45", "n_45_60", "n_gt60", "age_gap_median", "kruskal_p", "spearman_rho_age",
                "spearman_p"]); w.writerows(frows)

# ---------------- re-run inventory ----------------
inv = defaultdict(lambda: dict(raw=0, sec=[], headline=0, stress=0, offlabel=0, missing=0, failed=0, t1w=0))
for p in glob.glob(f"{OUT}/raw/*.csv"):
    m, s = os.path.basename(p)[:-4].split("__", 1); m = ALIAS.get(m, m)
    inv[m]["raw"] += 1
    try:
        rows = list(csv.DictReader(open(p)))
        r = ([x for x in rows if x.get("orientation") == "axis_00"] or rows[:1])[0]
        inv[m]["sec"].append(float(r["seconds"]))
    except Exception: pass
STRESS = {"MRA", "DWI", "EPI", "qT1"}
for (m, s), c in cells.items():
    st = c["status"]
    if st == "ok" or st.startswith("failed"):
        inv[m]["headline"] += 1; inv[m]["t1w"] += c["modality"] == "T1w"; inv[m]["failed"] += st.startswith("failed")
    elif st == "infra_missing": inv[m]["missing"] += 1
with open(f"{OUT}/human_rerun_inventory_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "raw_canonical_cells", "headline_cells", "headline_t1w_cells", "headline_failed",
                "infra_missing_cells", "median_s_per_cell", "sum_logged_s_all_raw", "est_hours_all_raw_plus_missing"])
    for m in sorted(inv):
        v = inv[m]; med = np.median(v["sec"]) if v["sec"] else np.nan
        w.writerow([m, v["raw"], v["headline"], v["t1w"], v["failed"], v["missing"], f"{med:.2f}", f"{sum(v['sec']):.0f}",
                    f"{(sum(v['sec']) + v['missing'] * med) / 3600:.2f}"])
print("done")
