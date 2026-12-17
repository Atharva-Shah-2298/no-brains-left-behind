"""Cross-species v2 aggregation (PROTOCOL §5-§7) over every grg1 raw cell, with v1 human raw for comparison.

Inputs
  ~/bex_results/raw_grg1/canonical/<method>__<dataset>__<subject>.csv   (--raw-grg1 DIR, the parent of canonical/)
  ~/bex_results/raw_grg1/canonical/_skipped_by_design.tsv               (if present)
  benchmark/results/raw/<method>__<subject>.csv                          (v1 human, --raw-v1)
  manifests (~/bex_data/...), registry_grg1.py (in/out of domain), audit/circularity_table.csv,
  optional NSD from nsd_from_masks.py (--nsd, default <out>/nsd_from_masks.csv)
Outputs (in --out, default benchmark/analysis/out/)
  cells_v2.csv               one row per (source, method, subject): status, domain, circ_guard, metrics, ITT
  coverage_v2.csv            status counts per (source, species, dataset, method): what has arrived
  summary_dataset_v2.csv     per (source, species, stratum, method, view): failure rate, coverage, median/IQR +
                             mean [bootstrap 95% CI] for every metric, ITT Dice / HD95 / nHD95
  summary_species_v2.csv     per (source, species, tier_group, convention, method, view): pooled median/IQR and
                             dataset-balanced mean with stratified bootstrap CI (dataset = stratum); quantitative
                             only when n_subjects >= 10 (PROTOCOL §6)
  stats_v2.csv               per stratum x view x metric: Friedman on the common set (methods with >= 90% coverage)
                             -> paired Wilcoxon all pairs, Holm-corrected; Cliff's delta
  rank_v2.csv, rank_tau_v2.csv  2,000 subject-bootstrap rank distributions; Kendall tau between Dice, HD95,
                             NSD (if available) and failure-adjusted (ITT) Dice rankings
  boundary_crossspecies_v2.csv  nHD95 = HD95 / cbrt(GT volume) per species x method x domain
  v1_vs_grg1_human.csv       paired v1 vs grg1 Dice per (method, dataset) on subjects ok in both
Views: headline = in_domain & no circularity_guard; transfer = all applicable cells & no guard;
guarded = guarded cells only (separate panel, PROTOCOL §7).
Runs on partial data: absent cells are `pending` (infra_missing with --final); coverage is always written.

Usage: python aggregate_v2.py [--source both|grg1|v1] [--out DIR] [--nboot 2000] [--final]
"""
from __future__ import annotations

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, kendalltau

import common as C

SUMMARY_METRICS = [m for m in C.METRICS] + ["itt_dice", "itt_hd95_mm", "itt_nhd95"]
STAT_METRICS = [("success", "dice"), ("success", "nhd95"), ("success", "nsd2_vox"), ("itt", "itt_dice"),
                ("itt", "itt_nhd95")]
SCHEMES = {"dice": ("dice", "mean", False), "hd95": ("hd95_mm", "median", True),
           "nsd2": ("nsd2_vox", "mean", False), "itt_dice": ("itt_dice", "mean", False)}


def in_view(c: dict, view: str) -> bool:
    if c["status"] == "skipped_by_design":
        return False
    if view == "headline":
        return c["domain"] == "in_domain" and not c["circ_guard"]
    if view == "transfer":
        return not c["circ_guard"]
    return bool(c["circ_guard"])  # guarded panel


def attempted(c):
    return c["status"] == "ok" or c["status"] in C.FAILED


def summarise_group(cs: list, nboot: int) -> dict:
    st = defaultdict(int)
    for c in cs:
        st[c["status"]] += 1
    att = st["ok"] + sum(st[s] for s in C.FAILED)
    app = len(cs)
    row = dict(n_applicable=app, n_attempted=att, **{f"n_{s}": st[s] for s in C.STATUSES if s != "skipped_by_design"},
               failure_rate=(att - st["ok"]) / att if att else np.nan, coverage=att / app if app else np.nan)
    oks = [c for c in cs if c["status"] == "ok"]
    for k in SUMMARY_METRICS:
        pool = cs if k.startswith("itt_") else oks
        d = C.describe([c.get(k, np.nan) for c in pool if attempted(c)], nboot)
        for kk, vv in d.items():
            row[f"{k}_{kk}"] = vv
    return row


def dataset_summaries(cells, nboot):
    groups = defaultdict(list)
    for c in cells:
        for view in ("headline", "transfer", "guarded"):
            if in_view(c, view):
                groups[(c["source"], c["species"], c["stratum"], c["method"], view)].append(c)
    rows = []
    for (src, sp, stt, m, view), cs in sorted(groups.items()):
        r = dict(source=src, species=sp, stratum=stt, dataset=cs[0]["dataset"], method=m, view=view,
                 domain=cs[0]["domain"], role=cs[0]["role"], gt_tier=cs[0]["gt_tier"],
                 convention=cs[0]["convention"], circ_status=cs[0]["circ_status"])
        r.update(summarise_group(cs, nboot))
        rows.append(r)
    return rows


def species_summaries(cells, nboot):
    groups = defaultdict(lambda: defaultdict(list))
    for c in cells:
        if c["tier_group"] == "survey" or c["modality"] in C.STRESS_MODALITIES:
            continue
        for view in ("headline", "transfer", "guarded"):
            if in_view(c, view):
                groups[(c["source"], c["species"], c["tier_group"], c["convention"], c["method"], view)][
                    c["stratum"]].append(c)
    rows = []
    for (src, sp, tg, conv, m, view), strata in sorted(groups.items()):
        allc = [c for cs in strata.values() for c in cs]
        subs = {(c["dataset"], c["subject"]) for c in allc if attempted(c)}
        r = dict(source=src, species=sp, tier_group=tg, convention=conv, method=m, view=view,
                 domain=allc[0]["domain"], role=allc[0]["role"], n_strata=len(strata),
                 strata=";".join(sorted(strata)), n_subjects=len(subs), quantitative=int(len(subs) >= 10))
        r.update(summarise_group(allc, 0))
        for k in ("dice", "nhd95", "itt_dice", "itt_nhd95", "nsd2_vox"):
            pool = [[c.get(k, np.nan) for c in cs if (c["status"] == "ok" if not k.startswith("itt") else attempted(c))]
                    for cs in strata.values()]
            est, lo, hi = C.stratified_boot_ci(pool, nboot)
            r[f"{k}_balanced_mean"], r[f"{k}_balanced_ci_lo"], r[f"{k}_balanced_ci_hi"] = est, lo, hi
        rows.append(r)
    return rows


def coverage_map(cells):
    cov = {}
    groups = defaultdict(list)
    for c in cells:
        if c["status"] != "skipped_by_design":
            groups[(c["source"], c["stratum"], c["method"])].append(c)
    for k, cs in groups.items():
        cov[k] = sum(attempted(c) for c in cs) / len(cs)
    return cov


def matrix(cells, src, stratum, view, metric, mode, cov, min_cov):
    """methods x subjects matrix on the common set for one stratum/view/metric (or None)."""
    by = defaultdict(dict)
    for c in cells:
        if c["source"] == src and c["stratum"] == stratum and in_view(c, view):
            by[c["method"]][c["subject"]] = c
    ms = sorted(m for m in by if cov.get((src, stratum, m), 0) >= min_cov)
    if len(ms) < 2:
        return None, None, None
    ok = (lambda c: c["status"] == "ok") if mode == "success" else attempted
    subs = set.intersection(*[{s for s, c in by[m].items() if ok(c) and math.isfinite(c.get(metric, np.nan))}
                              for m in ms])
    subs = sorted(subs)
    if len(subs) < 5:
        return ms, subs, None
    X = np.array([[by[m][s][metric] for s in subs] for m in ms], float)
    return ms, subs, X


def stats(cells, nboot, min_cov):
    cov = coverage_map(cells)
    keys = sorted({(c["source"], c["stratum"]) for c in cells})
    srows, rrows, trows = [], [], []
    rng = C.rng()
    for src, stt in keys:
        for view in ("headline", "transfer"):
            for mode, metric in STAT_METRICS:
                ms, subs, X = matrix(cells, src, stt, view, metric, mode, cov, min_cov)
                if X is None:
                    continue
                base = dict(source=src, stratum=stt, view=view, metric=metric, n_subjects=len(subs))
                if len(ms) >= 3:
                    try:
                        fr = friedmanchisquare(*X)
                        fs, fp = float(fr.statistic), float(fr.pvalue)
                    except ValueError:
                        fs, fp = np.nan, np.nan
                    srows.append(dict(base, test="friedman", a="ALL", b="", n_methods=len(ms), stat=fs, p=fp,
                                      methods=";".join(ms)))
                tmp, ps = [], []
                for i, j in itertools.combinations(range(len(ms)), 2):
                    st, p = C.wilcoxon_safe(X[i], X[j])
                    ps.append(p)
                    tmp.append(dict(base, test="wilcoxon", a=ms[i], b=ms[j], n_methods=2, stat=st, p=p,
                                    cliffs_delta=C.cliffs(X[i], X[j]), median_a=np.median(X[i]),
                                    median_b=np.median(X[j])))
                for r, pa in zip(tmp, C.holm(ps)):
                    r["p_holm"] = pa
                srows += tmp
            # ranking stability on this stratum/view
            mats = {}
            for sc, (metric, agg, lower) in SCHEMES.items():
                mode = "itt" if metric.startswith("itt") else "success"
                ms, subs, X = matrix(cells, src, stt, view, metric, mode, cov, min_cov)
                if X is not None and len(ms) >= 3:
                    mats[sc] = (ms, X, agg, lower)
            if not mats:
                continue
            common_ms = sorted(set.intersection(*[set(v[0]) for v in mats.values()]))
            if len(common_ms) < 3:
                continue
            ranks = {sc: [] for sc in mats}
            full = {}
            for sc, (ms, X, agg, lower) in mats.items():
                X = X[[ms.index(m) for m in common_ms]]
                mats[sc] = (common_ms, X, agg, lower)
                full[sc] = _rank(X, agg, lower)
            for _ in range(nboot):
                rk = {}
                for sc, (ms, X, agg, lower) in mats.items():
                    idx = rng.integers(0, X.shape[1], X.shape[1])
                    rk[sc] = _rank(X[:, idx], agg, lower)
                    ranks[sc].append(rk[sc])
                for a, b in itertools.combinations(sorted(rk), 2):
                    trows.append((src, stt, view, a, b, kendalltau(rk[a], rk[b])[0]))
            for sc in mats:
                R = np.array(ranks[sc])
                for i, m in enumerate(common_ms):
                    r = R[:, i] if len(R) else np.array([full[sc][i]])
                    rrows.append(dict(source=src, stratum=stt, view=view, scheme=sc, method=m,
                                      n_subjects=mats[sc][1].shape[1], n_methods=len(common_ms),
                                      full_rank=full[sc][i], mean_rank=r.mean(), median_rank=np.median(r),
                                      rank_lo95=np.percentile(r, 2.5), rank_hi95=np.percentile(r, 97.5),
                                      p_top1=(r == 1).mean()))
            for a, b in itertools.combinations(sorted(full), 2):
                trows.append((src, stt, view, a, b, "full", kendalltau(full[a], full[b])[0]))
    # collapse tau rows
    agg = defaultdict(list)
    fulltau = {}
    for t in trows:
        if len(t) == 7:
            fulltau[t[:5]] = t[6]
        else:
            agg[t[:5]].append(t[5])
    tau_rows = []
    for k in sorted(set(agg) | set(fulltau)):
        v = np.array(agg.get(k, []), float)
        tau_rows.append(dict(source=k[0], stratum=k[1], view=k[2], scheme_a=k[3], scheme_b=k[4],
                             tau_full=fulltau.get(k, np.nan),
                             tau_boot_mean=np.nanmean(v) if len(v) else np.nan,
                             tau_lo95=np.nanpercentile(v, 2.5) if len(v) else np.nan,
                             tau_hi95=np.nanpercentile(v, 97.5) if len(v) else np.nan, n_boot=len(v)))
    return srows, rrows, tau_rows


def _rank(X, agg, lower):
    s = np.median(X, 1) if agg == "median" else X.mean(1)
    s = s if lower else -s
    order = np.argsort(s, kind="stable")
    r = np.empty(len(s), int)
    r[order] = np.arange(1, len(s) + 1)
    return r


def boundary(cells, nboot):
    g = defaultdict(list)
    for c in cells:
        if c["status"] == "ok" and not c["circ_guard"] and c["tier_group"] != "survey":
            g[(c["source"], c["species"], c["method"], c["domain"])].append(c)
    rows = []
    for (src, sp, m, dom), cs in sorted(g.items()):
        d = C.describe([c["nhd95"] for c in cs], nboot)
        rows.append(dict(source=src, species=sp, method=m, domain=dom, n=d["n"],
                         nhd95_median=d["median"], nhd95_q1=d["q1"], nhd95_q3=d["q3"], nhd95_mean=d["mean"],
                         nhd95_ci_lo=d["ci_lo"], nhd95_ci_hi=d["ci_hi"],
                         hd95_mm_median=np.median([c["hd95_mm"] for c in cs]),
                         gt_ml_median=np.nanmedian([c["gt_ml"] for c in cs]),
                         tail_rate_nhd95_gt_0p10=np.mean([c["nhd95"] > 0.10 for c in cs])))
    return rows


def v1_vs_grg1(cells):
    v1 = {(c["method"], c["subject"]): c for c in cells if c["source"] == "v1"}
    g = defaultdict(list)
    for c in cells:
        if c["source"] != "grg1" or c["species"] != "human":
            continue
        o = v1.get((c["method"], c["subject"]))
        if o is None or not attempted(c):
            continue
        g[(c["method"], c["dataset"])].append((o, c))
    rows = []
    for (m, ds), prs in sorted(g.items()):
        both = [(o, c) for o, c in prs if o["status"] == "ok" and c["status"] == "ok"]
        dv1 = np.array([o["dice"] for o, _ in both]); dv2 = np.array([c["dice"] for _, c in both])
        rows.append(dict(method=m, dataset=ds, n_pairs=len(prs), n_both_ok=len(both),
                         n_status_changed=sum(o["status"] != c["status"] for o, c in prs),
                         dice_v1_median=np.median(dv1) if len(dv1) else np.nan,
                         dice_grg1_median=np.median(dv2) if len(dv2) else np.nan,
                         dice_diff_median=np.median(dv2 - dv1) if len(dv1) else np.nan,
                         dice_absdiff_max=np.max(np.abs(dv2 - dv1)) if len(dv1) else np.nan,
                         n_identical_1e6=int(np.sum(np.abs(dv2 - dv1) < 1e-6)) if len(dv1) else 0))
    return rows


CELL_COLS = ["source", "method", "species", "dataset", "stratum", "subject", "modality", "gt_tier", "tier_group",
             "convention", "role", "domain", "circ_status", "circ_guard", "circ_basis", "battery_subset",
             "no_manifest", "status", "error", "dice", "jaccard", "hd95_mm", "hd95_vox", "nhd95", "assd_mm",
             "assd_vox", "sensitivity", "specificity", "pred_gt_ratio", "abs_vol_err_pct", "nsd1_vox", "nsd2_vox",
             "nsd1_mm", "nsd2_mm", "gt_ml", "pred_voxels", "gt_voxels", "seconds", "itt_dice", "itt_hd95_mm",
             "itt_nhd95", "raw_path"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["both", "grg1", "v1"], default="both")
    ap.add_argument("--raw-grg1", default=str(C.RAW_GRG1))
    ap.add_argument("--raw-v1", default=str(C.RAW_V1))
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--nsd", default="", help="nsd_from_masks.py CSV (default <out>/nsd_from_masks.csv)")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--final", action="store_true", help="missing applicable cells -> infra_missing (not pending)")
    ap.add_argument("--include-t2w", action="store_true", help="also read manifest_T2w.tsv (dataset suffixed _T2w)")
    ap.add_argument("--skip-stats", action="store_true", help="summaries only (fast)")
    a = ap.parse_args()
    out = Path(a.out)
    nsd = Path(a.nsd) if a.nsd else out / "nsd_from_masks.csv"
    cells = []
    for src in (["grg1", "v1"] if a.source == "both" else [a.source]):
        cs = C.load_cells(src, final=a.final, out_dir=out, raw_grg1=Path(a.raw_grg1), raw_v1=Path(a.raw_v1),
                          include_t2w=a.include_t2w, nsd_csv=nsd if src == "grg1" else None)
        print(f"[{src}] cells={len(cs)} raw={sum(1 for c in cs if c['raw_path'])}")
        cells += cs
    if not cells:
        print("no raw cells found; nothing to aggregate")
        C.write_csv(out / "coverage_v2.csv", [], ["source", "species", "dataset", "method"])
        return
    C.write_csv(out / "cells_v2.csv", cells, CELL_COLS)
    cov = C.coverage_report(cells)
    C.write_csv(out / "coverage_v2.csv", cov)
    by_src = defaultdict(lambda: defaultdict(int))
    for c in cells:
        by_src[c["source"]][c["status"]] += 1
    for s, st in by_src.items():
        print(f"[{s}] status counts: {dict(st)}")
    C.write_csv(out / "summary_dataset_v2.csv", dataset_summaries(cells, a.nboot))
    C.write_csv(out / "summary_species_v2.csv", species_summaries(cells, a.nboot))
    C.write_csv(out / "boundary_crossspecies_v2.csv", boundary(cells, a.nboot))
    if a.source == "both":
        C.write_csv(out / "v1_vs_grg1_human.csv", v1_vs_grg1(cells))
    unaudited = sorted({(c["method"], c["species"], c["dataset"]) for c in cells
                        if c["raw_path"] and c["circ_basis"] == "no audit entry"})
    C.write_csv(out / "circularity_unaudited_v2.csv",
                [dict(method=m, species=s, dataset=d) for m, s, d in unaudited], ["method", "species", "dataset"])
    if a.skip_stats:
        return
    srows, rrows, trows = stats(cells, a.nboot, a.min_coverage)
    C.write_csv(out / "stats_v2.csv", srows)
    C.write_csv(out / "rank_v2.csv", rrows)
    C.write_csv(out / "rank_tau_v2.csv", trows)


if __name__ == "__main__":
    main()
