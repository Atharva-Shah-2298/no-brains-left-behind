import csv, glob, os
M = "/N/scratch/atsubhas/brain-extraction-methods"
subs = {r["subject_id"]: r for r in csv.DictReader(open(f"{M}/results/subjects.tsv"), delimiter="\t")}
rows = []
for f in sorted(glob.glob(f"{M}/results/raw/*.csv")):
    b = os.path.basename(f)[:-4]
    if "__" not in b: continue
    method, subject = b.split("__", 1)
    cell = list(csv.DictReader(open(f)))
    if not any(r.get("dice") not in (None, "", "nan", "NaN") for r in cell): continue  # marker/phantom
    sp = cell[0].get("species", "?")
    s = subs.get(subject)
    if not s: continue
    rows.append([method, subject, sp, s["image_path"], s["gt_path"], f])
with open(f"{M}/results/cells_overlays.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    for i, r in enumerate(rows, 1): w.writerow([i] + r)
print(f"cells_overlays.tsv: {len(rows)} scored cells to render")
