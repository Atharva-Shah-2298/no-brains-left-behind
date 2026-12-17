"""Exploratory sensitivity of pre-specified test a1 (pose-prior strength -> orientation drop) to the rotation-validity
finding: the same test, grouping, outcome summary and bootstrap as assumption_failure.py, with the per-subject drop
recomputed (i) over the 24 lossless axis orientations only and (ii) over the lossless plus the interpolation-valid
oblique orientations (battery_v2.py drop_axis / drop_valid). Not part of the Holm family.

Output out/a1_sensitivity_v2.csv (one row per drop definition), printed summary.
Usage: python a1_sensitivity.py
"""
from __future__ import annotations

import assumption_failure as AF
import common as C


def main():
    out = C.OUT_DEFAULT
    pri = AF.load_priors(C.ANALYSIS / "method_priors_coded.csv", unverified_as_unknown=False)
    bat = [r for r in C.read_csv(out / "battery_cells_v2.csv") if r["source"] == "grg1"]
    rows = []
    for col in ("drop", "drop_axis", "drop_valid"):
        b = [dict(r, drop=r[col]) for r in bat]
        ori = AF.orientation_outcomes(b, all_species=False, guarded_ok=False)
        hard = [(m, o["drop"]) for m, o in ori.items() if pri.get(m, {}).get("pose_strength") == 2]
        soft = [(m, o["drop"]) for m, o in ori.items() if pri.get(m, {}).get("pose_strength") in (0, 1)]
        t = AF.mwu_test("a1", "orientation_drop", hard, soft, "pose_strength=2", "pose_strength<=1", 2000,
                        f"sensitivity_{col}")
        rows.append(t)
        print(f"{col}: n {t['n_a']} vs {t['n_b']}, medians {C.fmt(t['median_a'])} vs {C.fmt(t['median_b'])}, "
              f"Cliff's delta {C.fmt(t['effect_value'])} [{C.fmt(t['effect_ci_lo'])}, {C.fmt(t['effect_ci_hi'])}], "
              f"p {C.fmt(t['p'])}")
    C.write_csv(out / "a1_sensitivity_v2.csv", rows)


if __name__ == "__main__":
    main()
