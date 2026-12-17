"""Freeze the orientation-battery subject subset (PROTOCOL.md §3).

min(all, 10) audit-passing subjects per dataset, drawn with a fixed seed before any v2 run.
Excluded: repeat-scan datasets (not independent subjects), survey-tier GT, protocol-excluded ids.
"""
import csv
import glob
import os
import random

SEED = 20261210
N = 10
SKIP_DATASETS = {
    "vienna_boch2023": "repeat scans of vienna_aon2024 dogs",
    "na216": "survey-tier GT; battery drawn from QC-accepted pseudo-GT later",
}
SKIP_IDS = {"MB_Colin27-1": "GT defect (PROTOCOL deviation 2026-12-10)"}
ROOT = os.path.expanduser("~/bex_data")


def audit_fails(d):
    bad = set()
    for p in glob.glob(os.path.join(d, "pairing_audit*.csv")):
        if "T2w" in os.path.basename(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                falsy = {"false", "0", "no", "fail"}
                failed = (r.get("fail") or "").strip().lower() not in {"", "false", "0", "no", "none"}
                failed |= any((r.get(k) or "").strip().lower() in falsy for k in ("shape_match", "affine_match", "pass", "status", "ok"))
                if failed:
                    bad.add(r.get("subject_id") or r.get("subject"))
    return bad


rows = []
for man in sorted(glob.glob(f"{ROOT}/*/manifest.tsv") + glob.glob(f"{ROOT}/*/*/manifest.tsv")):
    d = os.path.dirname(man)
    bad = audit_fails(d)
    with open(man, newline="") as f:
        recs = list(csv.DictReader(f, delimiter="\t"))
    by_ds = {}
    for r in recs:
        by_ds.setdefault(r["dataset"], []).append(r)
    for ds, rs in sorted(by_ds.items()):
        if ds in SKIP_DATASETS:
            continue
        species = rs[0]["species"]
        pool = sorted({r["subject_id"] for r in rs} - bad - set(SKIP_IDS))
        rng = random.Random(f"{SEED}:{species}:{ds}")
        pick = sorted(rng.sample(pool, min(N, len(pool))))
        rows += [(species, ds, s) for s in pick]

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "battery_subjects.tsv")
with open(out, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["species", "dataset", "subject_id"])
    w.writerows(rows)
print(out, len(rows))
