"""Protocol-v1.0 (PROTOCOL.md §5-§6) re-analysis of the human canonical sweep. NO new inference.

Reads results/raw/*.csv (+ raw_battery/, review_nsd.csv, ~/bex_data/human/human_image_geometry.csv)
and writes *_v2 outputs alongside the v1 files (v1 CSVs are never touched):

  human_cell_status_v2.csv     one row per (method, subject): status + metrics
  human_metrics_v2.csv         failure rate + success-only median/IQR + mean[boot 95% CI] on every
                               metric + intent-to-treat (fail -> Dice 0, HD95 = image diagonal)
  human_stats_v2.csv           per dataset: Friedman (common set) -> paired Wilcoxon, Holm, Cliff's delta
  human_rank_v2.csv            bootstrap rank distributions per ranking scheme
  human_rank_tau_v2.csv        Kendall tau between ranking schemes (bootstrap mean + 95% CI)
  human_ants_subset_v2.csv     ANTs (low-coverage) vs every method on ANTs' own subjects
  human_stress_panel_v2.csv    off-label modality panel (EPI/DWI/MRA/qT1), n + missing subjects
  human_headline_v2.csv        recomputed REVIEW_STORY headline quantities (key,value)
  figures_human/fig_human_stress_panel_v2.{png,pdf}

Status (§5): ok | failed_crash | failed_timeout | failed_empty (pred < 1% GT volume) |
skipped_by_design (method not applicable to modality) | infra_missing (no record for an applicable cell).
Failure rate = failed_* / (ok + failed_*). Common set (§6): intersection over methods with >=90%
coverage of a dataset; lower-coverage methods (ANTs: 12/dataset subsample) reported separately.
"""
import csv, glob, os, re, argparse, itertools
from collections import defaultdict
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, kendalltau

BENCH = "/home/athshah/mammalian-brain-extraction-review/benchmark"
ap_ = argparse.ArgumentParser()
ap_.add_argument("--bench", default=BENCH)
ap_.add_argument("--geometry", default=os.path.expanduser("~/bex_data/human/human_image_geometry.csv"))
ap_.add_argument("--nboot", type=int, default=2000)
args = ap_.parse_args()
BENCH = args.bench
RAW, RAWB = f"{BENCH}/results/raw", f"{BENCH}/results/raw_battery"
MAN, OUT = f"{BENCH}/results/human_subjects.tsv", f"{BENCH}/results"
FIG = f"{OUT}/figures_human"
NB = args.nboot
rng = np.random.default_rng(12345)

T1_ONLY = {"evac", "robex", "fs_watershed", "ants", "deepbet"}
STRUCT = {"T1w", "T2w", "PDw", "FLAIR"}
STRESS = {"MRA", "DWI", "EPI", "qT1"}
PURE_T1_DS = ["NFBS", "CC359", "LPBA40", "Mindboggle101"]
# ANTs template extraction (~10 min/vol CPU) was run on a fixed 12-subject/dataset subsample by design;
# its unrun cells are neither failures nor infra gaps.
SUBSAMPLE_BY_DESIGN = {"ants"}
# Raw files use the wrapper id `brainchop`; the model run is MindGrab (brainchop --skull-strip).
# v2 outputs label it `mindgrab` (raw alias: brainchop).
ALIAS = {"brainchop": "mindgrab"}
applicable = lambda m, mod: (mod == "T1w") if m in T1_ONLY else mod in STRUCT
METRICS = ["dice", "jaccard", "hd95_mm", "hd95_vox", "assd_mm", "assd_vox", "sensitivity",
           "specificity", "pred_gt_ratio", "abs_vol_err_pct", "nsd1", "nsd2", "seconds"]
LOWER_BETTER = {"hd95_mm", "hd95_vox", "assd_mm", "assd_vox", "abs_vol_err_pct", "seconds"}

meta = {r["subject_id"]: r for r in csv.DictReader(open(MAN, newline=""), delimiter="\t")}
geom = {}
if os.path.exists(args.geometry):
    for r in csv.DictReader(open(args.geometry)):
        if r["diag_mm"]:
            geom[r["subject_id"]] = (float(r["diag_mm"]),
                                     np.mean([float(r["dx"]), float(r["dy"]), float(r["dz"])]))
nsd = {}
if os.path.exists(f"{OUT}/review_nsd.csv"):
    for r in csv.DictReader(open(f"{OUT}/review_nsd.csv")):
        nsd[(ALIAS.get(r["method"], r["method"]), r["subject"])] = (float(r["nsd1"]), float(r["nsd2"]))


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


# ---------------- per-cell status ----------------
files = {}
for p in glob.glob(f"{RAW}/*.csv"):
    b = os.path.basename(p)[:-4]
    if "__" in b:
        m, s = b.split("__", 1); m = ALIAS.get(m, m)
        if s in meta:
            files[(m, s)] = p
methods = sorted({m for m, _ in files})
cells = {}  # (m,s) -> dict
for m in methods:
    for s, md in meta.items():
        mod = md.get("modality", "T1w")
        rec = dict(method=m, subject=s, dataset=md["dataset"], modality=mod, gt_tier=md["gt_tier"],
                   applicable=int(applicable(m, mod)), error="")
        p = files.get((m, s))
        if p is None:
            rec["status"] = ("skipped_by_design" if not rec["applicable"] else
                             "not_attempted_subsample" if m in SUBSAMPLE_BY_DESIGN else "infra_missing")
            cells[(m, s)] = rec
            continue
        try:
            rows = list(csv.DictReader(open(p)))
            can = [x for x in rows if x.get("orientation") == "axis_00"] or rows[:1]
            r = can[0]
            ok = fnum(r.get("ok")) == 1.0
            err = (r.get("error") or "").strip()
        except Exception as ex:  # unparseable record = the run crashed mid-write
            r, ok, err = {}, False, f"unparseable record: {ex}"[:120]
        if not r or "dice" not in r:
            ok, err = False, err or "malformed record"
        rec["error"] = err
        if not ok:
            rec["status"] = "failed_timeout" if "timeout" in err.lower() else "failed_crash"
        else:
            pv, gv = fnum(r["pred_voxels"]), fnum(r["gt_voxels"])
            rec["status"] = "failed_empty" if (gv > 0 and pv < 0.01 * gv) else "ok"
            rec.update(dice=fnum(r["dice"]), jaccard=fnum(r["jaccard"]), hd95_mm=fnum(r["hd95_mm"]),
                       assd_mm=fnum(r["assd_mm"]), sensitivity=fnum(r["sensitivity"]),
                       specificity=fnum(r["specificity"]), seconds=fnum(r["seconds"]),
                       pred_gt_ratio=pv / gv if gv > 0 else np.nan,
                       abs_vol_err_pct=100 * abs(pv - gv) / gv if gv > 0 else np.nan)
            if s in geom:
                rec["hd95_vox"] = rec["hd95_mm"] / geom[s][1]
                rec["assd_vox"] = rec["assd_mm"] / geom[s][1]
            if (m, s) in nsd:
                rec["nsd1"], rec["nsd2"] = nsd[(m, s)]
        # intent-to-treat view
        if rec["status"] == "ok":
            rec["itt_dice"], rec["itt_hd95_mm"] = rec["dice"], rec["hd95_mm"]
        elif rec["status"].startswith("failed"):
            rec["itt_dice"] = 0.0
            rec["itt_hd95_mm"] = geom[s][0] if s in geom else np.nan
        cells[(m, s)] = rec
        if not rec["applicable"]:
            rec["status_offlabel"] = rec["status"]; rec["status"] = "skipped_by_design"

cols = ["method", "subject", "dataset", "modality", "gt_tier", "applicable", "status", "error"] + \
       [k for k in METRICS] + ["itt_dice", "itt_hd95_mm"]
with open(f"{OUT}/human_cell_status_v2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader()
    for k in sorted(cells):
        w.writerow({c: (f"{v:.6g}" if isinstance(v, float) else v) for c, v in cells[k].items()})


# ---------------- aggregation ----------------
def boot_mean_ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) < 3: return (np.nan, np.nan)
    idx = rng.integers(0, len(v), (NB, len(v)))
    bm = v[idx].mean(1)
    return float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def describe(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if not len(v): return dict(n=0)
    lo, hi = boot_mean_ci(v)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=len(v), median=med, q1=q1, q3=q3, mean=v.mean(), ci_lo=lo, ci_hi=hi)


def scope_cells(m, ds=None):
    return [c for (mm, s), c in cells.items() if mm == m and c["status"] != "skipped_by_design"
            and (ds is None or c["dataset"] == ds)]


datasets = sorted({c["dataset"] for c in cells.values()})
mrows = []
for m in methods:
    for ds in [None] + datasets:
        cs = scope_cells(m, ds)
        if not cs: continue
        st = defaultdict(int)
        for c in cs: st[c["status"]] += 1
        att = st["ok"] + st["failed_crash"] + st["failed_timeout"] + st["failed_empty"]
        if att == 0: continue
        row = dict(method=m, dataset=ds or "ALL_HEADLINE", n_applicable=len(cs), n_attempted=att,
                   n_ok=st["ok"], n_failed_crash=st["failed_crash"], n_failed_timeout=st["failed_timeout"],
                   n_failed_empty=st["failed_empty"], n_infra_missing=st["infra_missing"],
                   failure_rate=(att - st["ok"]) / att, coverage=att / len(cs))
        oks = [c for c in cs if c["status"] == "ok"]
        for k in METRICS:
            for kk, vv in describe([c.get(k, np.nan) for c in oks]).items():
                row[f"{k}_{kk}"] = vv
        for k in ("itt_dice", "itt_hd95_mm"):
            for kk, vv in describe([c.get(k, np.nan) for c in cs if "itt_dice" in c]).items():
                row[f"{k}_{kk}"] = vv
        mrows.append(row)
mcols = list(dict.fromkeys(k for r in mrows for k in r))
with open(f"{OUT}/human_metrics_v2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, mcols); w.writeheader()
    for r in mrows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
cov = {(r["method"], r["dataset"]): r["coverage"] for r in mrows}


# ---------------- stats per dataset ----------------
def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def common_set(ds, view):
    """view='success': subjects where every high-coverage method is ok; 'itt': attempted by all."""
    hm = [m for m in methods if cov.get((m, ds), 0) >= 0.9]
    subs = None
    for m in hm:
        ss = {s for (mm, s), c in cells.items() if mm == m and c["dataset"] == ds and
              (c["status"] == "ok" if view == "success" else "itt_dice" in c and c["status"] != "skipped_by_design")}
        subs = ss if subs is None else subs & ss
    return hm, sorted(subs or [])


srows = []
for ds in datasets:
    for view, metric in [("success", "dice"), ("success", "hd95_mm"), ("itt", "itt_dice"), ("itt", "itt_hd95_mm")]:
        hm, subs = common_set(ds, view)
        if len(hm) < 3 or len(subs) < 5: continue
        X = np.array([[cells[(m, s)][metric] for s in subs] for m in hm])
        if not np.all(np.isfinite(X)):
            keep = np.all(np.isfinite(X), 0); X = X[:, keep]; subs = [s for s, k in zip(subs, keep) if k]
        fr = friedmanchisquare(*X)
        srows.append(dict(dataset=ds, view=view, metric=metric, test="friedman", a="ALL", b="",
                          n_subjects=len(subs), n_methods=len(hm), stat=fr.statistic, p=fr.pvalue,
                          p_holm="", cliffs_delta="", median_a="", median_b="", methods=";".join(hm)))
        pairs = list(itertools.combinations(range(len(hm)), 2)); ps, tmp = [], []
        for i, j in pairs:
            d = X[i] - X[j]
            try: res = wilcoxon(X[i], X[j]); st, p = res.statistic, res.pvalue
            except ValueError: st, p = 0.0, 1.0
            ps.append(p)
            tmp.append(dict(dataset=ds, view=view, metric=metric, test="wilcoxon", a=hm[i], b=hm[j],
                            n_subjects=len(subs), n_methods=2, stat=st, p=p,
                            cliffs_delta=cliffs(X[i], X[j]), median_a=np.median(X[i]), median_b=np.median(X[j]),
                            methods=""))
        for r, pa in zip(tmp, holm(np.array(ps))): r["p_holm"] = pa
        srows += tmp
with open(f"{OUT}/human_stats_v2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(srows[0])); w.writeheader()
    for r in srows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


# ---------------- ranking stability (pooled pure-T1, common set, ANTs excluded) ----------------
hm_all = [m for m in methods if all(cov.get((m, d), 0) >= 0.9 for d in PURE_T1_DS)]
pool = sorted(set.intersection(*[{s for (mm, s), c in cells.items() if mm == m and c["dataset"] in PURE_T1_DS
                                  and c["status"] != "skipped_by_design" and "itt_dice" in c} for m in hm_all]))
pool_nsd = [s for s in pool if all((m, s) in nsd for m in hm_all) and all(cells[(m, s)]["status"] == "ok" for m in hm_all)]


def score(m, subs, scheme):
    if scheme == "dice": v = [cells[(m, s)].get("dice", np.nan) for s in subs]; return -np.nanmedian(v) if False else -np.nanmean(v)
    if scheme == "hd95": return np.nanmedian([cells[(m, s)].get("hd95_mm", np.nan) for s in subs])
    if scheme == "itt_dice": return -np.mean([cells[(m, s)]["itt_dice"] for s in subs])
    if scheme == "nsd2": return -np.mean([cells[(m, s)]["nsd2"] for s in subs])


SCHEMES = ["dice", "hd95", "itt_dice", "nsd2"]
pool_arr, nsd_arr = np.array(pool), np.array(pool_nsd)
ranks = {sc: {m: [] for m in hm_all} for sc in SCHEMES}
taus = defaultdict(list)
for _ in range(NB):
    bs = list(rng.choice(pool_arr, len(pool_arr)))
    bn = list(rng.choice(nsd_arr, len(nsd_arr))) if len(nsd_arr) else []
    rk = {}
    for sc in SCHEMES:
        subs = bn if sc == "nsd2" else bs
        if not subs: continue
        order = sorted(hm_all, key=lambda m: score(m, subs, sc))
        rk[sc] = [order.index(m) + 1 for m in hm_all]
        for m in hm_all: ranks[sc][m].append(order.index(m) + 1)
    for a, b in itertools.combinations(rk, 2):
        taus[(a, b)].append(kendalltau(rk[a], rk[b])[0])
with open(f"{OUT}/human_rank_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scheme", "method", "n_subjects", "mean_rank", "median_rank", "rank_lo95", "rank_hi95", "p_top1"] +
               [f"p_rank{i}" for i in range(1, len(hm_all) + 1)])
    for sc in SCHEMES:
        for m in hm_all:
            r = np.array(ranks[sc][m])
            if not len(r): continue
            w.writerow([sc, m, len(pool_nsd) if sc == "nsd2" else len(pool), f"{r.mean():.3f}", int(np.median(r)),
                        int(np.percentile(r, 2.5)), int(np.percentile(r, 97.5)), f"{(r == 1).mean():.4f}"] +
                       [f"{(r == i).mean():.4f}" for i in range(1, len(hm_all) + 1)])
with open(f"{OUT}/human_rank_tau_v2.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scheme_a", "scheme_b", "tau_mean", "tau_lo95", "tau_hi95", "n_boot"])
    for (a, b), t in taus.items():
        t = np.array(t, float)
        w.writerow([a, b, f"{np.nanmean(t):.4f}", f"{np.nanpercentile(t, 2.5):.4f}", f"{np.nanpercentile(t, 97.5):.4f}", len(t)])
    # also stability of each scheme vs its full-data ranking
    for sc in SCHEMES:
        subs = pool_nsd if sc == "nsd2" else pool
        if not subs: continue
        full = sorted(hm_all, key=lambda m: score(m, subs, sc)); fr = [full.index(m) + 1 for m in hm_all]
        tt = [kendalltau(fr, [ranks[sc][m][i] for m in hm_all])[0] for i in range(NB)]
        w.writerow([sc, f"{sc}_full_data", f"{np.nanmean(tt):.4f}", f"{np.nanpercentile(tt, 2.5):.4f}",
                    f"{np.nanpercentile(tt, 97.5):.4f}", NB])


# ---------------- low-coverage methods on their own subjects ----------------
low = [m for m in methods if m not in hm_all]
arows = []
for lm in low:
    subs = sorted(s for (mm, s), c in cells.items() if mm == lm and c["status"] == "ok")
    for m in methods:
        pair = [s for s in subs if cells[(m, s)]["status"] == "ok"]
        a = [cells[(m, s)]["dice"] for s in pair]; h = [cells[(m, s)]["hd95_mm"] for s in pair]
        d = describe(a)
        lmv = [cells[(lm, s)]["dice"] for s in pair]
        try: p = wilcoxon(a, lmv).pvalue if m != lm else np.nan
        except ValueError: p = np.nan
        arows.append([lm, m, len(pair), f"{d.get('median', np.nan):.4f}", f"{d.get('q1', np.nan):.4f}",
                      f"{d.get('q3', np.nan):.4f}", f"{d.get('mean', np.nan):.4f}", f"{d.get('ci_lo', np.nan):.4f}",
                      f"{d.get('ci_hi', np.nan):.4f}", f"{np.nanmedian(h):.3f}",
                      f"{cliffs(a, lmv):.4f}" if pair else "", f"{p:.4g}"])
with open(f"{OUT}/human_ants_subset_v2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["low_coverage_method", "method", "n_paired", "dice_median", "dice_q1", "dice_q3", "dice_mean",
                "dice_ci_lo", "dice_ci_hi", "hd95_median", "cliffs_delta_vs_low", "wilcoxon_p_vs_low"])
    w.writerows(arows)


# ---------------- stress panel ----------------
stress_rows = []
for m in methods:
    if m in T1_ONLY: continue
    for mod in sorted(STRESS):
        subs = sorted(s for s, md in meta.items() if md.get("modality") == mod)
        if not subs: continue
        cs = [cells[(m, s)] for s in subs]
        okc = [c for c in cs if c.get("status_offlabel") == "ok"]
        miss = [c["subject"] for c in cs if (m, c["subject"]) not in files]
        fail = [c["subject"] for c in cs if c.get("status_offlabel", "").startswith("failed")]
        d = describe([c["dice"] for c in okc]); h = describe([c["hd95_mm"] for c in okc])
        att = len(okc) + len(fail)
        stress_rows.append(dict(method=m, modality=mod, n_subjects=len(subs), n_attempted=att, n_ok=len(okc),
                                n_failed=len(fail), failure_rate=(len(fail) / att) if att else np.nan,
                                dice_median=d.get("median", np.nan), dice_q1=d.get("q1", np.nan),
                                dice_q3=d.get("q3", np.nan), dice_mean=d.get("mean", np.nan),
                                dice_ci_lo=d.get("ci_lo", np.nan), dice_ci_hi=d.get("ci_hi", np.nan),
                                hd95_median=h.get("median", np.nan),
                                itt_dice_mean=(sum(c["dice"] for c in okc) / att) if att else np.nan,
                                failed_subjects=";".join(fail), missing_subjects=";".join(miss)))
with open(f"{OUT}/human_stress_panel_v2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(stress_rows[0])); w.writeheader()
    for r in stress_rows: w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    smods = sorted({r["modality"] for r in stress_rows}); sm = sorted({r["method"] for r in stress_rows})
    fig, axes = plt.subplots(1, len(smods), figsize=(3.2 * len(smods), 3.6), sharey=True)
    for ax, mod in zip(np.atleast_1d(axes), smods):
        data, labels = [], []
        for m in sm:
            v = [cells[(m, s)]["dice"] for s, md in meta.items() if md.get("modality") == mod
                 and cells[(m, s)].get("status_offlabel") == "ok"]
            data.append(v if v else [np.nan]); labels.append(f"{m} (n={len(v)})")
        ax.boxplot(data, vert=False, showfliers=True, flierprops=dict(markersize=2))
        ax.set_yticks(range(1, len(labels) + 1), labels)
        ax.set_title(mod); ax.set_xlim(0, 1); ax.set_xlabel("Dice (ok cells)")
    fig.suptitle("Human modality stress panel (off-headline; SynthStrip corpus)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(f"{FIG}/fig_human_stress_panel_v2.{ext}", dpi=150)
    plt.close(fig)
except Exception as ex:
    print("figure skipped:", ex)


# ---------------- headline quantities for NUMBERS_V2 ----------------
H = []
def put(k, v): H.append((k, v if isinstance(v, str) else f"{v:.4f}"))
ok_ = lambda m, pred=lambda c: True: [c for (mm, s), c in cells.items() if mm == m and c["status"] == "ok" and pred(c)]
for r in mrows:
    if r["dataset"] == "ALL_HEADLINE":
        m = r["method"]
        for k in ("dice", "hd95_mm", "specificity", "sensitivity", "pred_gt_ratio", "abs_vol_err_pct", "seconds"):
            put(f"{m}.{k}.median", r.get(f"{k}_median", np.nan)); put(f"{m}.{k}.mean", r.get(f"{k}_mean", np.nan))
        put(f"{m}.dice.ci", f"{r.get('dice_ci_lo', np.nan):.4f}-{r.get('dice_ci_hi', np.nan):.4f}")
        put(f"{m}.failure_rate", r["failure_rate"]); put(f"{m}.n_ok", float(r["n_ok"]))
        put(f"{m}.itt_dice.mean", r.get("itt_dice_mean", np.nan))
        inf = [c["dice"] for c in ok_(m, lambda c: "infant" in c["subject"].lower())]
        if inf: put(f"{m}.infant_dice.mean", float(np.mean(inf))); put(f"{m}.infant_dice.median", float(np.median(inf))); put(f"{m}.infant_n", float(len(inf)))
        cc = re.compile(r"CC359_CC\d+_(\w+?)_(\d+)_(\d+)_([MF])"); grp = defaultdict(list)
        for c in ok_(m, lambda c: c["dataset"] == "CC359"):
            g = cc.match(c["subject"])
            if g: grp[g.group(1) + g.group(2)].append(c["dice"])
        if len(grp) > 1:
            gm = {g: np.mean(v) for g, v in grp.items()}; put(f"{m}.site_gap_mean", max(gm.values()) - min(gm.values()))
            gmd = {g: np.median(v) for g, v in grp.items()}; put(f"{m}.site_gap_median", max(gmd.values()) - min(gmd.values()))
for sc in SCHEMES:
    for m in hm_all:
        r = np.array(ranks[sc][m])
        if len(r): put(f"rank.{sc}.{m}.p_top1", float((r == 1).mean()))
for (a, b), t in taus.items(): put(f"tau.{a}_vs_{b}", float(np.nanmean(t)))
put("rank.pool_n", float(len(pool))); put("rank.pool_nsd_n", float(len(pool_nsd))); put("rank.methods", ";".join(hm_all))
# orientation battery: canonical vs worst over all battery orientations
bat = defaultdict(lambda: ([], []))
for p in glob.glob(f"{RAWB}/*.csv"):
    m, s = os.path.basename(p)[:-4].split("__", 1); m = ALIAS.get(m, m)
    try: rows = list(csv.DictReader(open(p)))
    except Exception: continue
    d = [fnum(x["dice"]) if fnum(x.get("ok")) == 1 else 0.0 for x in rows]
    can = [fnum(x["dice"]) for x in rows if x.get("orientation") == "axis_00" and fnum(x.get("ok")) == 1]
    if can and d:
        bat[m][0].append(can[0]); bat[m][1].append(np.nanmin(d))
        bat[m + "#mean"][0].append(can[0]); bat[m + "#mean"][1].append(np.nanmean(d))
for m, (c, wv) in sorted(bat.items()):
    tag = "mean" if m.endswith("#mean") else "worst"; mm = m.split("#")[0]
    put(f"{mm}.battery.n", float(len(c))); put(f"{mm}.battery.canonical_mean", float(np.mean(c)))
    put(f"{mm}.battery.{tag}_mean", float(np.mean(wv)))
with open(f"{OUT}/human_headline_v2.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["key", "value"]); w.writerows(H)

stat_counts = defaultdict(int)
for c in cells.values(): stat_counts[c["status"]] += 1
print("status counts:", dict(stat_counts))
print("high-coverage methods:", hm_all, "| low-coverage:", low, "| pool n:", len(pool), "nsd pool n:", len(pool_nsd))
