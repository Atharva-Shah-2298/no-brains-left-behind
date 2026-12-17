"""Build the QC manifest with a STATUS for every cell, so nothing is shown unlabelled."""
import csv, glob, json, os

M = "/N/scratch/atsubhas/brain-extraction-methods"
R = f"{M}/results"

# status source 1: cells that ARE in the scored table
scored = set()
for r in csv.DictReader(open(f"{R}/summary.csv")):
    scored.add((r["method"], r["species"]))

# status source 2: non-result cells, with their mechanistic category
noncat = {}
p = f"{R}/cannot_process.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p)):
        noncat[(r["method"], r["subject"])] = r["category"]

# rat circularity: PROVEN for rs2net (0/20 unseen in fold 1); suspected for camri/ben
CIRCULAR = {("rs2net", "rat"): "PROVEN train-on-test (0/20 unseen)",
            ("camri", "rat"): "suspected train-on-test (CAMRI's own model)",
            ("ben", "rat"): "suspected train-on-test (Rat-T2WI-94T-CAMRI ckpt; clean 7T ckpt = 0.708)"}

have = {os.path.basename(f)[:-4] for f in glob.glob(f"{R}/overlays/*.png")}
cells = []
for r in csv.reader(open(f"{R}/cells_overlays.tsv"), delimiter="\t"):
    if len(r) < 4:
        continue
    _, method, subject, species = r[0], r[1], r[2], r[3]
    key = f"{method}__{subject}"
    if key not in have:
        continue
    cat = noncat.get((method, subject))
    if cat:
        status = cat                      # not_measured_timeout | cannot_process | ...
    elif (method, species) in scored:
        status = "scored"
    else:
        status = "not_in_table"
    cell = {"id": key, "method": method, "species": species, "subject": subject,
            "status": status, "img": f"overlays/{key}.png"}
    circ = CIRCULAR.get((method, species))
    if circ:
        cell["circularity"] = circ
    cells.append(cell)

cells.sort(key=lambda c: (c["species"], c["method"], c["subject"]))
json.dump(cells, open(f"{R}/qc_manifest.json", "w"))
from collections import Counter
print(f"qc_manifest.json: {len(cells)} cells")
print("  by status:", dict(Counter(c["status"] for c in cells)))
print("  circularity-flagged:", sum(1 for c in cells if "circularity" in c))
