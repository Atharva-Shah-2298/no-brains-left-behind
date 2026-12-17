"""Orientation outcomes on the frozen battery subset (PROTOCOL §3, §5), per method x species.

Inputs
  ~/bex_results/raw_grg1/battery36/<method>__<dataset>__<subject>.csv  (24 proper axis rotations incl. identity +
                                       1+12 SO(3) rows, PROTOCOL §10 2026-12-10; --raw-grg1 parent dir)
  benchmark/results/raw_battery/<method>__<subject>.csv               (v1 human battery, 48 axis incl. reflections +
                                       24 SO(3), --source v1; NOT the frozen subset, so it is reported with subset=none)
  benchmark/protocol/battery5_subjects.tsv (frozen subset), manifests, registry, audit/circularity_table.csv
Outputs (--out, default benchmark/analysis/out/)
  battery_cells_v2.csv    per (method, subject): standard Dice, mean / worst ITT Dice over the 36 orientations
                          (24 axis incl. identity + 12 non-identity SO(3); v1: 72), drop = standard - worst, success
                          rate (share of orientations with Dice >= 0.8), n orientations present, completeness
  battery_summary_v2.csv  per (source, method, species, domain): n subjects, median/IQR + bootstrap CI of standard,
                          mean, worst Dice and drop; success rate; angle at half-failure (SO(3): logistic fit of
                          success on rotation angle, theta at p = 0.5, and the empirical first angle with success
                          rate < 0.5); v1 axis battery split into proper rotations vs reflections (grg1 has none)
  battery_angle_profile_v2.csv  per (source, method, species, battery, angle class): success rate and mean Dice
Failed orientations count as Dice 0 (ITT). A subject whose standard orientation failed has no drop (n_std_failed).
Cells stopped by the futility rule before they ran have no CSV; they enter (grg1 source) with every orientation a
timeout, from status.py's cells.tsv (common.load_systematic).
Partial data: incomplete cell files are used and flagged (complete=0); counts are always reported.

Usage: python battery_v2.py [--source grg1|v1] [--out DIR] [--nboot 2000] [--no-subset-filter]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C

SUCCESS = 0.8


def axis_angles() -> dict:
    """{axis_label: (rotation angle deg of the proper part, is_reflection)} for orient.all_axis_orientations()."""
    import itertools
    out = {}
    idx = 0
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i in range(3):
                M[i, perm[i]] = signs[i]
            det = round(np.linalg.det(M))
            R = M if det > 0 else -M
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
            out[f"axis_{idx:02d}"] = (round(ang), int(det < 0))
            idx += 1
    return out


AXIS = axis_angles()
_SO3 = re.compile(r"so3_([0-9.]+)deg")


def orient_info(label: str):
    if label in AXIS:
        a, refl = AXIS[label]
        return "axis", a, refl
    m = _SO3.match(label or "")
    if m:
        return "so3", float(m.group(1)), 0
    return "unknown", float("nan"), 0


def cell_outcomes(rows: list) -> dict:
    per = []
    std = None
    for r in rows:
        bat, ang, refl = orient_info(r.get("orientation", ""))
        st = C.classify(r)
        d = C.finite(r.get("dice")) if st == "ok" else 0.0
        if r.get("orientation") == "axis_00":
            std = (st, d)
        if bat == "so3" and ang == 0.0:
            continue  # SO(3) identity duplicates axis_00
        per.append(dict(battery=bat, angle=ang, reflection=refl, status=st, dice=d if math.isfinite(d) else 0.0))
    return dict(std=std, per=per)


def logistic_theta50(x, y):
    """Fit P(success) = 1/(1+exp(-(b0+b1*x))) by Newton-IRLS; return theta with p=0.5 (deg) or censoring code."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5:
        return np.nan, "too_few"
    if y.mean() >= 0.999:
        return np.nan, "never_fails"
    if y.mean() <= 0.001:
        return np.nan, "always_fails"
    xs = x / 180.0
    X = np.column_stack([np.ones_like(xs), xs])
    b = np.zeros(2)
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    if b[1] >= 0:
        return np.nan, "no_decline"
    th = -b[0] / b[1] * 180.0
    if th > 180:
        return np.nan, "beyond_180"
    if th < 0:
        return np.nan, "below_0"
    return th, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["grg1", "v1"], default="grg1")
    ap.add_argument("--raw-grg1", default=str(C.RAW_GRG1))
    ap.add_argument("--raw-battery-v1", default=str(C.RAWB_V1))
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--no-subset-filter", action="store_true",
                    help="use every battery file, not only the frozen subset (automatic for --source v1)")
    a = ap.parse_args()
    out = Path(a.out)
    man = C.load_manifests()
    # grg1: raw_grg1/battery36 (24 proper axis rotations + 12 SO(3) + identity, PROTOCOL §10 2026-12-10);
    # v1: 48 axis (incl. reflections) + 24 SO(3)
    files = C.list_raw(a.source, "battery36" if a.source == "grg1" else "battery", raw_grg1=Path(a.raw_grg1),
                       rawb_v1=Path(a.raw_battery_v1), manifest=man)
    n_axis_full, n_so3_full = (24, 12) if a.source == "grg1" else (48, 24)
    subset = C.load_battery_subset()
    use_filter = a.source == "grg1" and not a.no_subset_filter
    circ = C.load_circularity()
    # SO(3) orientations a perfect extractor could pass: the ground truth's own rotate-and-back round trip
    # (so3_ceiling.py) keeps Dice >= CEILING_OK. Thin-slab / anisotropic grids lose brain out of the field of view
    # when rotated in voxel space, so their failures there are not the method's.
    CEILING_OK = 0.9
    ceil = {}
    cpath = out / "so3_ceiling_v2.csv"
    if cpath.exists():
        for r in C.read_csv(cpath):
            ceil[(r["species"], r["dataset"], r["subject"], round(float(r["angle_deg"]), 1))] = float(r["ceiling_dice"])
    suffix = "" if a.source == "grg1" else "_v1"
    crow, n_off = [], 0
    cells = [(k, C._read_rows(p)) for k, p in sorted(files.items())]
    if a.source == "grg1":
        sys.path.insert(0, str(C.HARNESS))
        import orient
        labels = [f"axis_{i:02d}" for i, o in enumerate(orient.all_axis_orientations()) if orient.is_proper(o)]
        labels += [f"so3_{x:05.1f}deg" for x, _ in orient.sampled_so3_rotations(seed=12345, n=12)]
        species = {(ds, s): sp for (sp, ds, s) in man}
        have = {(m, ds, s) for (m, _sp, ds, s) in files}
        for m, ds, s in sorted(C.load_systematic("battery") - have):
            if (ds, s) in species:
                cells.append(((m, species[(ds, s)], ds, s),
                              [dict(orientation=lab, ok="0.0", dice="0.0", error="timeout_systematic") for lab in labels]))
    for (m, sp, ds, s), rows in cells:
        if use_filter and (sp, ds, s) not in subset:
            n_off += 1
            continue
        oc = cell_outcomes(rows)
        per = oc["per"]
        dom, _ = C.domain_of(m, sp)
        cst, _, _ = C.circ_lookup(circ, m, sp, ds)
        d = np.array([x["dice"] for x in per]) if per else np.array([])
        std_st, std_d = oc["std"] if oc["std"] else ("missing", np.nan)
        n_axis = sum(x["battery"] == "axis" for x in per)
        n_so3 = sum(x["battery"] == "so3" for x in per)
        r = dict(source=a.source, method=m, species=sp, dataset=ds, subject=s, domain=dom, circ_status=cst,
                 circ_guard=int(cst in ("proven", "suspected")), tier_group=C.TIER_GROUP.get(
                     man.get((sp, ds, s), {}).get("gt_tier", ""), "unknown"),
                 subset="frozen" if use_filter else "none", std_status=std_st,
                 std_dice=std_d if std_st == "ok" else (0.0 if std_st in C.FAILED else np.nan),
                 n_orient=len(per), n_axis=n_axis, n_so3=n_so3,
                 complete=int(n_axis == n_axis_full and n_so3 >= n_so3_full),
                 n_failed_orient=sum(x["status"] != "ok" for x in per))
        if len(d):
            r.update(mean_dice=d.mean(), worst_dice=d.min(), success_rate=(d >= SUCCESS).mean(),
                     drop=(std_d - d.min()) if std_st == "ok" else np.nan)
            ax = np.array([x["dice"] for x in per if x["battery"] == "axis"])
            refl = np.array([x["dice"] for x in per if x["battery"] == "axis" and x["reflection"]])
            prop = np.array([x["dice"] for x in per if x["battery"] == "axis" and not x["reflection"]])
            so = np.array([x["dice"] for x in per if x["battery"] == "so3"])
            sov = np.array([x["dice"] for x in per if x["battery"] == "so3"
                            and ceil.get((sp, ds, s, round(x["angle"], 1)), 0.0) >= CEILING_OK])
            sov95 = np.array([x["dice"] for x in per if x["battery"] == "so3"
                              and ceil.get((sp, ds, s, round(x["angle"], 1)), 0.0) >= 0.95])
            okstd = std_st == "ok"
            r.update(axis_worst=ax.min() if len(ax) else np.nan, so3_worst=so.min() if len(so) else np.nan,
                     axis_success=(ax >= SUCCESS).mean() if len(ax) else np.nan,
                     so3_success=(so >= SUCCESS).mean() if len(so) else np.nan,
                     n_so3_valid=len(sov), so3_success_valid=(sov >= SUCCESS).mean() if len(sov) else np.nan,
                     n_so3_valid95=len(sov95),
                     so3_success_valid95=(sov95 >= SUCCESS).mean() if len(sov95) else np.nan,
                     # sensitivity outcomes for pre-specified test (a): drop over lossless orientations only, and
                     # over lossless + interpolation-valid oblique orientations
                     drop_axis=(std_d - ax.min()) if okstd and len(ax) else np.nan,
                     drop_valid=(std_d - np.concatenate([ax, sov]).min()) if okstd and len(ax) else np.nan,
                     axis_proper_success=(prop >= SUCCESS).mean() if len(prop) else np.nan,
                     axis_reflection_success=(refl >= SUCCESS).mean() if len(refl) else np.nan)
        r["_per"] = per
        crow.append(r)
    print(f"battery cells: {len(crow)} used, {n_off} outside the frozen subset skipped")
    cols = [k for k in dict.fromkeys(k for r in crow for k in r) if k != "_per"]
    C.write_csv(out / f"battery_cells_v2{suffix}.csv", crow, cols or ["source", "method"])

    groups = defaultdict(list)
    for r in crow:
        groups[(r["source"], r["method"], r["species"], r["domain"])].append(r)
    srows, prow = [], []
    for (src, m, sp, dom), rs in sorted(groups.items()):
        row = dict(source=src, method=m, species=sp, domain=dom, n_subjects=len(rs),
                   n_complete=sum(r["complete"] for r in rs), n_std_failed=sum(r["std_status"] in C.FAILED for r in rs),
                   n_guarded=sum(r["circ_guard"] for r in rs), datasets=";".join(sorted({r["dataset"] for r in rs})))
        clean = [r for r in rs if not r["circ_guard"]]
        for k in ("std_dice", "mean_dice", "worst_dice", "drop", "success_rate", "axis_success", "so3_success",
                  "axis_proper_success", "axis_reflection_success"):
            d = C.describe([r.get(k, np.nan) for r in clean], a.nboot)
            row.update({f"{k}_{kk}": vv for kk, vv in d.items() if kk in ("n", "median", "q1", "q3", "mean",
                                                                          "ci_lo", "ci_hi")})
        so = [(x["angle"], float(x["dice"] >= SUCCESS)) for r in clean for x in r["_per"] if x["battery"] == "so3"]
        # SO(3) identity: the standard-orientation outcome at 0 deg
        so += [(0.0, float(r["std_dice"] >= SUCCESS)) for r in clean if math.isfinite(r["std_dice"])]
        th, code = logistic_theta50([x for x, _ in so], [y for _, y in so])
        row.update(theta50_logistic_deg=th, theta50_code=code)
        prof = defaultdict(list)
        for ang, y in so:
            prof[ang].append(y)
        emp = next((ang for ang in sorted(prof) if np.mean(prof[ang]) < 0.5), np.nan)
        row["theta50_empirical_deg"] = emp
        srows.append(row)
        bins = defaultdict(list)
        for r in clean:
            for x in r["_per"]:
                key = (x["battery"], x["angle"], x["reflection"])
                bins[key].append(x["dice"])
        for (bat, ang, refl), ds_ in sorted(bins.items()):
            ds_ = np.array(ds_)
            prow.append(dict(source=src, method=m, species=sp, domain=dom, battery=bat, angle_deg=ang,
                             reflection=refl, n=len(ds_), success_rate=(ds_ >= SUCCESS).mean(),
                             mean_dice=ds_.mean(), min_dice=ds_.min()))
    C.write_csv(out / f"battery_summary_v2{suffix}.csv", srows, list(dict.fromkeys(k for r in srows for k in r))
                or ["source", "method"])
    C.write_csv(out / f"battery_angle_profile_v2{suffix}.csv", prow,
                list(dict.fromkeys(k for r in prow for k in r)) or ["source", "method"])


if __name__ == "__main__":
    main()
