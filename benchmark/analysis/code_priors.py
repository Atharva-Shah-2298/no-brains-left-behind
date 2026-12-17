"""Freeze the mechanical coding of encoded priors per benchmarked method (input to assumption_failure.py).

Inputs : review/extraction.csv (prior_* free-text fields), benchmark/analysis/method_crosswalk.csv
         (registry method id -> extraction catalog_id), benchmark/harness/registry_grg1.py (role, claimed).
Output : benchmark/analysis/method_priors_coded.csv (one row per registry method) + its sha256 on stdout.

Coding rule (common.code_prior / common.pose_strength, fixed before any result exists):
  strip a leading "UNVERIFIED:" (verified=0); then the field's first word decides
  yes | no | partial | n/a -> na | anything else -> unknown.
  pose_strength: 0 = no; 1 = partial, or yes without a hard-pose keyword (augmentation-limited / slice-wise);
  2 = yes with a hard-pose keyword (regist|reorient|conform|must|require|standard orientation|standard space|
  template|atlas|aligned|orientation helper|expects).
Run once, before results; re-running must reproduce the same sha256 unless extraction.csv changed.

Usage: python code_priors.py [--out PATH]
"""
import argparse
import hashlib

import common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.ANALYSIS / "method_priors_coded.csv"))
    a = ap.parse_args()
    pri = C.load_priors()
    rows = []
    for m, r in sorted(pri.items()):
        r = dict(r)
        r["role"] = C.role_of(m)
        r["claimed"] = ";".join(C.claimed_of(m))
        rows.append(r)
    C.write_csv(a.out, rows)
    print("sha256", hashlib.sha256(open(a.out, "rb").read()).hexdigest())
    for k in ("pose_orientation_prior", "pose_strength", "intensity_prior"):
        cnt = {}
        for r in rows:
            cnt[r[k]] = cnt.get(r[k], 0) + 1
        print(k, dict(sorted(cnt.items(), key=str)))


if __name__ == "__main__":
    main()
