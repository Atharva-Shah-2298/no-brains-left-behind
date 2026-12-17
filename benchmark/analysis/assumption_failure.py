"""Encoded assumption -> measured failure (EXECUTION_PLAN 5.1). Implements PRESPECIFIED_TESTS.md exactly.

Inputs
  benchmark/analysis/method_priors_coded.csv  (frozen prior coding, sha256 recorded in PRESPECIFIED_TESTS.md)
  <out>/cells_v2.csv          (aggregate_v2.py; grg1 standard-orientation cells, ITT Dice, nHD95, guards, domain)
  <out>/battery_cells_v2.csv  (battery_v2.py; per-subject drop on the frozen battery subset)
  --qc CSV (optional)         QC decisions with columns method, subject and a failure-mode column
                              (failure_mode | mode | tag); FOV/neck and leak tags feed test c3
Outputs (--out)
  assumption_failure.csv        one row per method: coded priors + measured outcomes (orientation drop, tail
                                rates, in-domain ITT Dice) per variant
  assumption_failure_pairs.csv  (method, out-of-domain species) pairs for (b): drop, phylo and brain-size distance
  assumption_failure_tests.csv  every pre-specified test: n per group, statistic, one-sided p, Holm p (primary
                                family a1/b1/c1), effect size + bootstrap CI, variant (primary | unverified_as_unknown
                                | all_species | guarded_included)
Tests (see PRESPECIFIED_TESTS.md for the rationale; nothing here may diverge from it):
  a1 MWU pose_strength 2 vs 0-1 on median orientation drop (H1 greater); a2 Spearman strength vs drop (H1 rho>0);
  a3 pose yes vs no descriptive; b1 Spearman phylo distance vs ITT Dice drop with within-method permutation p;
  b2 same with brain-size distance; b3 partial Spearman (phylo | size); c1 MWU intensity yes vs no on nHD95>0.10
  tail rate (H1 greater); c2 dataset-p90 HD95 tail; c3 QC FOV/neck/leak tag rate; c4 ITT tail rate.
A group with < 3 methods -> descriptive only (p blank). Methods need >= 5 evaluable cells.

Usage: python assumption_failure.py [--out DIR] [--nperm 10000] [--nboot 2000] [--qc CSV]
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr

import common as C

MIN_CELLS = 5
MIN_GROUP = 3
TAIL = 0.10
# PRESPECIFIED_TESTS.md (b): rounded TimeTree 5 medians (Myr) and reference brain volumes (ml)
CLADE = {"human": "primate", "macaque": "primate", "marmoset": "primate", "rat": "rodent", "mouse": "rodent",
         "rabbit": "lago", "pig": "laur", "dog": "laur"}
V_REF = {"human": 1200, "macaque": 90, "marmoset": 8, "rat": 2.3, "mouse": 0.45, "pig": 100, "rabbit": 10, "dog": 80}


def myr(a: str, b: str) -> float:
    if a == b:
        return 0.0
    s = {a, b}
    if s == {"rat", "mouse"}:
        return 13.0
    if s == {"human", "macaque"}:
        return 29.0
    if "marmoset" in s and s <= {"human", "macaque", "marmoset"}:
        return 43.0
    if s == {"pig", "dog"}:
        return 76.0
    ca, cb = CLADE[a], CLADE[b]
    if {ca, cb} == {"rodent", "lago"}:
        return 82.0
    if "laur" in (ca, cb):
        return 94.0
    return 87.0  # primate vs rodent/rabbit


def load_priors(path: Path, unverified_as_unknown: bool) -> dict:
    pri = {}
    for r in C.read_csv(path):
        r = dict(r)
        if unverified_as_unknown:
            for k in ("pose_orientation", "intensity"):
                if r.get(f"{k}_verified") == "0":
                    r[f"{k}_prior"] = "unknown"
            if r.get("pose_orientation_verified") == "0":
                r["pose_strength"] = ""
        r["pose_strength"] = int(float(r["pose_strength"])) if r.get("pose_strength") not in ("", None) else None
        pri[r["method"]] = r
    return pri


def boot_cliffs(a, b, nboot, seed=C.SEED):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    r = C.rng(seed)
    v = [C.cliffs(a[r.integers(0, len(a), len(a))], b[r.integers(0, len(b), len(b))]) for _ in range(nboot)]
    return tuple(np.percentile(v, [2.5, 97.5]))


def boot_spearman(x, y, nboot, seed=C.SEED):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        return np.nan, np.nan
    r = C.rng(seed)
    v = []
    for _ in range(nboot):
        i = r.integers(0, len(x), len(x))
        if np.ptp(x[i]) and np.ptp(y[i]):
            v.append(spearmanr(x[i], y[i])[0])
    return tuple(np.percentile(v, [2.5, 97.5])) if v else (np.nan, np.nan)


def mwu_test(name, outcome, ga, gb, la, lb, nboot, variant):
    a = [v for _, v in ga]
    b = [v for _, v in gb]
    row = dict(test=name, variant=variant, outcome=outcome, group_a=la, group_b=lb, n_a=len(a), n_b=len(b),
               median_a=np.median(a) if a else np.nan, median_b=np.median(b) if b else np.nan,
               methods_a=";".join(m for m, _ in ga), methods_b=";".join(m for m, _ in gb), h1="a > b")
    if len(a) >= MIN_GROUP and len(b) >= MIN_GROUP:
        u = mannwhitneyu(a, b, alternative="greater")
        lo, hi = boot_cliffs(a, b, nboot)
        row.update(stat=float(u.statistic), p=float(u.pvalue), effect="cliffs_delta", effect_value=C.cliffs(a, b),
                   effect_ci_lo=lo, effect_ci_hi=hi)
    else:
        row.update(note=f"descriptive only (group < {MIN_GROUP} methods)",
                   effect="cliffs_delta", effect_value=C.cliffs(a, b) if a and b else np.nan)
    return row


def spearman_test(name, outcome, pairs_, nboot, variant, perm_groups=None, nperm=0):
    x = np.array([p[1] for p in pairs_], float)
    y = np.array([p[2] for p in pairs_], float)
    row = dict(test=name, variant=variant, outcome=outcome, n_a=len(x), h1="rho > 0")
    if len(x) < 4 or not np.ptp(x) or not np.ptp(y):
        row.update(note="too few / constant")
        return row
    rho, p = spearmanr(x, y, alternative="greater")
    lo, hi = boot_spearman(x, y, nboot)
    row.update(stat=float(rho), p=float(p), effect="spearman_rho", effect_value=float(rho), effect_ci_lo=lo,
               effect_ci_hi=hi, p_method="asymptotic")
    if perm_groups is not None and nperm:
        r = C.rng()
        groups = defaultdict(list)
        for i, g in enumerate(perm_groups):
            groups[g].append(i)
        ge = 0
        for _ in range(nperm):
            xp = x.copy()
            for idx in groups.values():
                if len(idx) > 1:
                    xp[idx] = x[r.permutation(idx)]
            rp = spearmanr(xp, y)[0] if np.ptp(xp) else 0.0
            ge += rp >= rho - 1e-12
        row.update(p=(ge + 1) / (nperm + 1), p_method=f"within-method permutation ({nperm})",
                   p_asymptotic=float(p))
    return row


def partial_spearman(x, z, y):
    rx, rz, ry = (rankdata(v) for v in (x, z, y))
    def resid(a, b):
        A = np.column_stack([np.ones_like(b), b])
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    ex, ey = resid(rx, rz), resid(ry, rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def cells_table(path):
    rows = C.read_csv(path)
    for c in rows:
        for k in ("itt_dice", "nhd95", "hd95_mm", "gt_ml", "dice"):
            c[k] = C.fnum(c.get(k))
        c["circ_guard"] = int(c.get("circ_guard") or 0)
    return [c for c in rows if c["source"] == "grg1" and c["tier_group"] != "survey"
            and c["modality"] not in C.STRESS_MODALITIES]


def orientation_outcomes(bat_rows, all_species, guarded_ok):
    per = defaultdict(lambda: defaultdict(list))
    for r in bat_rows:
        if r["tier_group"] == "survey" or (int(r["circ_guard"]) and not guarded_ok) or r["std_status"] != "ok":
            continue
        d = C.fnum(r.get("drop"))
        if not math.isfinite(d):
            continue
        key = "in" if r["domain"] == "in_domain" else "all"
        per[r["method"]]["in" if key == "in" else "ood"].append((d, C.fnum(r.get("success_rate"))))
    out = {}
    for m, g in per.items():
        src, flag = ("in", 0) if (g["in"] and not all_species) else ("both", 1)
        vals = g["in"] if src == "in" else g["in"] + g["ood"]
        if len(vals) >= MIN_CELLS:
            out[m] = dict(drop=float(np.median([v[0] for v in vals])),
                          success=float(np.median([v[1] for v in vals])), n_battery=len(vals),
                          battery_all_species=flag)
    return out


def tail_outcomes(cells, all_species, guarded_ok, qc):
    p90 = {}
    by = defaultdict(list)
    for c in cells:
        if c["status"] == "ok" and (guarded_ok or not c["circ_guard"]) and math.isfinite(c["hd95_mm"]):
            by[c["stratum"]].append(c["hd95_mm"])
    for k, v in by.items():
        p90[k] = np.percentile(v, 90)
    per = defaultdict(list)
    for c in cells:
        if (c["circ_guard"] and not guarded_ok) or c["status"] in ("skipped_by_design", "pending", "infra_missing"):
            continue
        if not all_species and c["domain"] != "in_domain":
            continue
        per[c["method"]].append(c)
    out = {}
    for m, cs in per.items():
        ok = [c for c in cs if c["status"] == "ok" and math.isfinite(c["nhd95"])]
        if len(ok) < MIN_CELLS:
            continue
        r = dict(tail_rate=np.mean([c["nhd95"] > TAIL for c in ok]),
                 tail_rate_p90=np.mean([c["hd95_mm"] > p90.get(c["stratum"], np.inf) for c in ok]),
                 tail_rate_itt=np.mean([c["status"] != "ok" or c["nhd95"] > TAIL for c in cs]),
                 n_ok_cells=len(ok), n_attempted=len(cs),
                 indomain_itt_dice_median=np.median([c["itt_dice"] for c in cs]))
        q = [qc[(m, c["subject"])] for c in ok if (m, c["subject"]) in qc]
        if len(q) >= MIN_CELLS:
            r["qc_fov_leak_rate"] = np.mean(q)
            r["n_qc"] = len(q)
        out[m] = r
    return out


def transfer_pairs(cells, guarded_ok):
    vt = defaultdict(dict)
    for c in cells:
        if math.isfinite(c["gt_ml"]):
            vt[c["species"]][(c["dataset"], c["subject"])] = c["gt_ml"]
    v_med = {sp: float(np.median(list(d.values()))) for sp, d in vt.items()}
    by = defaultdict(lambda: defaultdict(list))
    for c in cells:
        if (c["circ_guard"] and not guarded_ok) or not (c["status"] == "ok" or c["status"] in C.FAILED):
            continue
        by[c["method"]][(c["species"], c["dataset"], c["domain"])].append(c["itt_dice"])
    rows = []
    for m, g in by.items():
        claimed = C.claimed_of(m)
        ind = [v for (sp, ds, dom), v in g.items() if dom == "in_domain"]
        if sum(len(v) for v in ind) < MIN_CELLS or not claimed:
            continue
        d_in = float(np.median([np.median(v) for v in ind]))
        ood = defaultdict(list)
        for (sp, ds, dom), v in g.items():
            if dom == "out_of_domain":
                ood[sp].append(v)
        for sp, dsl in ood.items():
            if sum(len(v) for v in dsl) < MIN_CELLS or sp not in CLADE:
                continue
            d_t = float(np.median([np.median(v) for v in dsl]))
            phylo = min(myr(sp, c) for c in claimed if c in CLADE)
            size = min(abs(math.log(v_med.get(sp, np.nan) / V_REF[c])) for c in claimed if c in V_REF)
            rows.append(dict(method=m, target_species=sp, claimed=";".join(claimed), d_in=d_in, d_target=d_t,
                             drop=d_in - d_t, phylo_myr=phylo, size_dist=size, v_target_ml=v_med.get(sp),
                             n_target_cells=sum(len(v) for v in dsl)))
    return rows


def load_qc(path):
    qc = {}
    if not path or not Path(path).exists():
        return qc
    rows = C.read_csv(path)
    col = next((k for k in ("failure_mode", "mode", "tag") if rows and k in rows[0]), None)
    if col is None:
        print(f"[info] {path}: no failure-mode column; c3 awaits QC tags")
        return qc
    for r in rows:
        t = (r.get(col) or "").lower()
        qc[(C.norm_method(r["method"]), r["subject"])] = float("fov" in t or "neck" in t or "leak" in t)
    return qc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--priors", default=str(C.ANALYSIS / "method_priors_coded.csv"))
    ap.add_argument("--qc", default="")
    ap.add_argument("--nperm", type=int, default=10000)
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    cp, bp = out / "cells_v2.csv", out / "battery_cells_v2.csv"
    cells = cells_table(cp) if cp.exists() else []
    bat = C.read_csv(bp) if bp.exists() else []
    bat = [r for r in bat if r.get("source") == "grg1"]
    qc = load_qc(a.qc)
    print(f"inputs: {len(cells)} grg1 cells, {len(bat)} battery cells, {len(qc)} QC tags")
    tests, mrows, prow_all = [], [], []
    variants = [("primary", False, False, False), ("unverified_as_unknown", True, False, False),
                ("all_species", False, True, False), ("guarded_included", False, False, True)]
    for variant, unv, alls, guard in variants:
        pri = load_priors(Path(a.priors), unv)
        ori = orientation_outcomes(bat, alls, guard)
        tail = tail_outcomes(cells, alls, guard, qc)
        prs = transfer_pairs(cells, guard)
        for m, p in sorted(pri.items()):
            mrows.append(dict(variant=variant, method=m, family=p["family"], role=p.get("role", ""),
                              pose_prior=p["pose_orientation_prior"], pose_strength=p["pose_strength"],
                              intensity_prior=p["intensity_prior"], **ori.get(m, {}), **tail.get(m, {})))
        for r in prs:
            prow_all.append(dict(variant=variant, **r))
        # (a)
        hard = [(m, o["drop"]) for m, o in ori.items() if pri.get(m, {}).get("pose_strength") == 2]
        soft = [(m, o["drop"]) for m, o in ori.items() if pri.get(m, {}).get("pose_strength") in (0, 1)]
        tests.append(mwu_test("a1", "orientation_drop", hard, soft, "pose_strength=2", "pose_strength<=1",
                              a.nboot, variant))
        tests.append(spearman_test("a2", "orientation_drop",
                                   [(m, pri[m]["pose_strength"], o["drop"]) for m, o in ori.items()
                                    if m in pri and pri[m]["pose_strength"] is not None], a.nboot, variant))
        yes = [(m, o["drop"]) for m, o in ori.items() if pri.get(m, {}).get("pose_orientation_prior") == "yes"]
        no = [(m, o["drop"]) for m, o in ori.items() if pri.get(m, {}).get("pose_orientation_prior") == "no"]
        t = mwu_test("a3", "orientation_drop", yes, no, "pose=yes", "pose=no", a.nboot, variant)
        t.update(stat=np.nan, p=np.nan, note="descriptive by pre-specification")
        tests.append(t)
        hs = [(m, -o["success"]) for m, o in ori.items() if pri.get(m, {}).get("pose_strength") == 2]
        ss = [(m, -o["success"]) for m, o in ori.items() if pri.get(m, {}).get("pose_strength") in (0, 1)]
        tests.append(mwu_test("a1_success", "neg_orientation_success_rate", hs, ss, "pose_strength=2",
                              "pose_strength<=1", a.nboot, variant))
        # (b)
        pairs_p = [(r["method"], r["phylo_myr"], r["drop"]) for r in prs]
        tests.append(spearman_test("b1", "ood_itt_dice_drop", pairs_p, a.nboot, variant,
                                   perm_groups=[r["method"] for r in prs], nperm=a.nperm))
        pairs_s = [(r["method"], r["size_dist"], r["drop"]) for r in prs if math.isfinite(r["size_dist"])]
        tests.append(spearman_test("b2", "ood_itt_dice_drop", pairs_s, a.nboot, variant,
                                   perm_groups=[r["method"] for r in prs if math.isfinite(r["size_dist"])],
                                   nperm=a.nperm))
        ok_b = [r for r in prs if math.isfinite(r["size_dist"])]
        if len(ok_b) >= 5:
            tests.append(dict(test="b3", variant=variant, outcome="ood_itt_dice_drop", n_a=len(ok_b),
                              effect="partial_spearman(phylo|size)",
                              effect_value=partial_spearman(np.array([r["phylo_myr"] for r in ok_b]),
                                                            np.array([r["size_dist"] for r in ok_b]),
                                                            np.array([r["drop"] for r in ok_b]))))
        else:
            tests.append(dict(test="b3", variant=variant, outcome="ood_itt_dice_drop", n_a=len(ok_b),
                              note="too few pairs"))
        # (c)
        for name, key in (("c1", "tail_rate"), ("c2", "tail_rate_p90"), ("c3", "qc_fov_leak_rate"),
                          ("c4", "tail_rate_itt")):
            ya = [(m, t_[key]) for m, t_ in tail.items() if key in t_ and pri.get(m, {}).get("intensity_prior") == "yes"]
            na = [(m, t_[key]) for m, t_ in tail.items() if key in t_ and pri.get(m, {}).get("intensity_prior") == "no"]
            tests.append(mwu_test(name, key, ya, na, "intensity=yes", "intensity=no", a.nboot, variant))
    # Holm over the primary family (a1, b1, c1) of the primary variant
    prim = [t for t in tests if t["variant"] == "primary" and t["test"] in ("a1", "b1", "c1")
            and isinstance(t.get("p"), float) and math.isfinite(t["p"])]
    if prim:
        for t, pa in zip(prim, C.holm([t["p"] for t in prim])):
            t["p_holm_primary"] = pa
    for t in tests:
        t["role"] = "primary" if (t["variant"] == "primary" and t["test"] in ("a1", "b1", "c1")) else "secondary"
    cols = ["test", "role", "variant", "outcome", "group_a", "group_b", "n_a", "n_b", "median_a", "median_b", "h1",
            "stat", "p", "p_method", "p_asymptotic", "p_holm_primary", "effect", "effect_value", "effect_ci_lo",
            "effect_ci_hi", "note", "methods_a", "methods_b"]
    C.write_csv(out / "assumption_failure_tests.csv", tests, cols)
    C.write_csv(out / "assumption_failure.csv", mrows)
    C.write_csv(out / "assumption_failure_pairs.csv", prow_all,
                list(dict.fromkeys(k for r in prow_all for k in r)) or ["variant", "method"])
    evaluable = {t["test"]: (t.get("n_a"), t.get("n_b")) for t in tests if t["variant"] == "primary"}
    print("primary-variant group sizes (n_a, n_b):", evaluable)


if __name__ == "__main__":
    main()
