"""Synthetic end-to-end test for transfer_matrix.py and assumption_failure.py (no real outcomes involved).

Builds a fake cells_v2.csv + battery_cells_v2.csv in a temporary directory with planted effects:
  orientation drop larger for pose_strength = 2 methods; out-of-domain ITT Dice falling with phylogenetic distance;
  more nHD95 > 0.10 tails for intensity-prior methods. It then runs both scripts on it and checks that the
  pre-specified tests are computed and recover the planted directions. Real data are never read or written.

Usage: python test_analysis_synthetic.py   (exit code 0 = pass; prints the primary test rows)
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import common as C
from assumption_failure import myr

HERE = Path(__file__).resolve().parent
SPECIES = ["human", "macaque", "marmoset", "rat", "mouse", "pig", "rabbit", "dog"]
V = {"human": 1200, "macaque": 90, "marmoset": 8, "rat": 2.3, "mouse": 0.45, "pig": 100, "rabbit": 10, "dog": 80}


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rng = np.random.default_rng(0)
    pri = {r["method"]: r for r in C.read_csv(HERE / "method_priors_coded.csv")}
    cells, bat = [], []
    for m, p in pri.items():
        claimed = C.claimed_of(m)
        for sp in SPECIES:
            dom, _ = C.domain_of(m, sp)
            if dom == "skipped_by_design":
                continue
            dist = min(myr(sp, c) for c in claimed) if claimed else 50.0
            for i in range(12):
                base = 0.95 - 0.006 * dist + rng.normal(0, 0.02)
                ok = rng.random() > (0.02 if dom == "in_domain" else 0.2)
                tail_p = 0.3 if p["intensity_prior"] == "yes" else 0.05
                nh = (0.2 if rng.random() < tail_p else 0.03) + abs(rng.normal(0, 0.005))
                d = float(np.clip(base, 0, 1)) if ok else 0.0
                cells.append(dict(source="grg1", method=m, species=sp, dataset=f"{sp}_ds", stratum=f"{sp}_ds",
                                  subject=f"s{i}", modality="T1w", tier_group="gold", role=C.role_of(m),
                                  domain=dom, circ_guard=0, status="ok" if ok else "failed_crash",
                                  dice=d if ok else "", itt_dice=d, nhd95=nh if ok else "",
                                  hd95_mm=nh * (V[sp] * 1000) ** (1 / 3) if ok else "", gt_ml=V[sp] * (1 + rng.normal(0, .05)),
                                  pred_gt_ratio=1.0))
            if dom == "in_domain":
                for i in range(10):
                    drop = (0.35 if p["pose_strength"] == "2" else 0.08) + abs(rng.normal(0, 0.05))
                    bat.append(dict(source="grg1", method=m, species=sp, dataset=f"{sp}_ds", subject=f"s{i}",
                                    domain=dom, circ_guard=0, tier_group="gold", std_status="ok", drop=drop,
                                    success_rate=1 - drop))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name, rows in (("cells_v2.csv", cells), ("battery_cells_v2.csv", bat)):
            with (td / name).open("w", newline="") as fh:
                w = csv.DictWriter(fh, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        for script, extra in (("transfer_matrix.py", ["--no-figures"]),
                              ("assumption_failure.py", ["--nperm", "500", "--nboot", "200"])):
            r = subprocess.run([sys.executable, str(HERE / script), "--out", str(td)] + extra,
                               capture_output=True, text=True)
            print(r.stdout[-1500:], r.stderr[-1500:])
            assert r.returncode == 0, f"{script} failed"
        tests = {(t["test"], t["variant"]): t for t in C.read_csv(td / "assumption_failure_tests.csv")}
        tr = C.read_csv(td / "transfer.csv")
        ok = True
        for k in ("a1", "b1", "c1"):
            t = tests[(k, "primary")]
            print(k, "n", t["n_a"], t["n_b"], "stat", t["stat"], "p", t["p"], "p_holm", t["p_holm_primary"],
                  "effect", t["effect_value"])
            ok &= t["p"] != "" and float(t["p"]) < 0.05
        print("transfer rows:", len(tr))
        ok &= len(tr) > 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
