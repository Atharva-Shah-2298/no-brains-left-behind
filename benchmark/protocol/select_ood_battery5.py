"""Freeze the out-of-domain subset and the reduced battery subsets (PROTOCOL §3/§4 deviations
2026-12-10), before any run that uses them.

ood_subjects.tsv       min(all, 10) audit-passing subjects per dataset, seed "20261211:ood:<species>:<dataset>"
                       (same exclusions as select_battery.py: repeat-scan dataset vienna_boch2023, survey-tier
                       na216 (marmoset is covered by the all-methods candidate stage), MB_Colin27-1)
battery5_subjects.tsv  min(n, 5) per dataset drawn from the frozen battery_subjects.tsv,
                       seed "20261211:battery5:<species>:<dataset>"
battery3_subjects.tsv  the first 3 (sorted subject_id) of each dataset's battery5 draw (slow methods)
"""
import csv
import glob
import os
import random
from collections import defaultdict

SEED = 20261211
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/bex_data")
SKIP_DATASETS = {"vienna_boch2023", "na216"}
SKIP_IDS = {"MB_Colin27-1"}


def audit_fails(d):
    """Same rule as select_battery.py."""
    bad = set()
    for p in glob.glob(os.path.join(d, "pairing_audit*.csv")):
        if "T2w" in os.path.basename(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                falsy = {"false", "0", "no", "fail"}
                failed = (r.get("fail") or "").strip().lower() not in {"", "false", "0", "no", "none"}
                failed |= any((r.get(k) or "").strip().lower() in falsy
                              for k in ("shape_match", "affine_match", "pass", "status", "ok"))
                if failed:
                    bad.add(r.get("subject_id") or r.get("subject"))
    return bad


def write(name, rows):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["species", "dataset", "subject_id"])
        w.writerows(rows)
    print(name, len(rows))


ood = []
for man in sorted(glob.glob(f"{ROOT}/*/manifest.tsv") + glob.glob(f"{ROOT}/*/*/manifest.tsv")):
    d = os.path.dirname(man)
    bad = audit_fails(d)
    with open(man, newline="") as f:
        recs = list(csv.DictReader(f, delimiter="\t"))
    by_ds = defaultdict(list)
    for r in recs:
        by_ds[r["dataset"]].append(r)
    for ds, rs in sorted(by_ds.items()):
        if ds in SKIP_DATASETS:
            continue
        species = rs[0]["species"]
        pool = sorted({r["subject_id"] for r in rs} - bad - SKIP_IDS)
        rng = random.Random(f"{SEED}:ood:{species}:{ds}")
        ood += [(species, ds, s) for s in sorted(rng.sample(pool, min(10, len(pool))))]
write("ood_subjects.tsv", ood)

bat = defaultdict(list)
with open(os.path.join(HERE, "battery_subjects.tsv"), newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        bat[(r["species"], r["dataset"])].append(r["subject_id"])
b5, b3 = [], []
for (sp, ds), subs in sorted(bat.items()):
    rng = random.Random(f"{SEED}:battery5:{sp}:{ds}")
    pick = sorted(rng.sample(sorted(subs), min(5, len(subs))))
    b5 += [(sp, ds, s) for s in pick]
    b3 += [(sp, ds, s) for s in pick[:3]]
write("battery5_subjects.tsv", b5)
write("battery3_subjects.tsv", b3)
