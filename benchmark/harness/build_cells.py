"""Build the (method, subject) cell list for the orientation-fair sweep array.

Reads M/results/methods.txt and M/results/subjects.tsv and writes
M/results/cells.tsv with one line per array task:

    idx  method  species  gt_tier  subject_id  image_path  gt_path

The 1-based line index (idx) is the SLURM array task id. The sbatch reads the
matching line for $SLURM_ARRAY_TASK_ID. Output CSV name is METHOD__SUBJECT.csv,
so resume-safety is handled per-cell by evaluate.py --resume.
"""
from __future__ import annotations

import csv
from pathlib import Path

RESULTS = Path("/N/scratch/atsubhas/brain-extraction-methods/results")
METHODS = RESULTS / "methods.txt"
SUBJECTS = RESULTS / "subjects.tsv"
CELLS = RESULTS / "cells.tsv"


def main() -> None:
    methods = [
        line.strip()
        for line in METHODS.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    with SUBJECTS.open() as handle:
        subjects = list(csv.DictReader(handle, delimiter="\t"))

    idx = 0
    with CELLS.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for method in methods:
            for sub in subjects:
                idx += 1
                writer.writerow(
                    [
                        idx,
                        method,
                        sub["species"],
                        sub["gt_tier"],
                        sub["subject_id"],
                        sub["image_path"],
                        sub["gt_path"],
                    ]
                )

    print(f"methods={len(methods)} subjects={len(subjects)} cells={idx}")
    print(f"wrote {CELLS}")


if __name__ == "__main__":
    main()
