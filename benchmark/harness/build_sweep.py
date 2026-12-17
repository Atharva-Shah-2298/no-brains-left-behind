"""Build the scoped full-sweep cell list and a fast diverse dry-run cell list.

The current manifest holds pig/rat/rabbit/dog (macaque is being restored, mouse
absent), so the 4 NHP-template methods and 5 mouse methods have no in-species
target and are excluded from this sweep; they run later on their own species.
"""
from __future__ import annotations

import csv
from pathlib import Path

RESULTS = Path("/N/scratch/atsubhas/brain-extraction-methods/results")
SUBJECTS = RESULTS / "subjects.tsv"

EXCLUDE = {  # no applicable species in the current manifest
    "animalwarper", "rhemap", "nhp", "preemacs",          # NHP (no macaque yet)
    "munet", "mbe", "antspynet", "antsxmouse", "spmmouse",  # mouse (no mouse data)
}
ALL_METHODS = [
    "atlasbrex", "ants", "nbest", "fsl_bet4animal", "ben", "pumba", "synthstrip",
    "animalwarper", "rhemap", "nhp", "preemacs", "rs2net", "camri", "aidamri",
    "samson", "munet", "mbe", "antspynet", "antsxmouse", "spmmouse", "bse",
    "deepbrain", "deepmri", "bet2", "brainchop", "robex", "afni_3dskullstrip",
    "fastsurfer", "fsl_bet", "hdbet", "evac", "deepbet", "brainmage", "pigbet",
    "sherm", "monstr", "bidirectional",
]
SWEEP_METHODS = [m for m in ALL_METHODS if m not in EXCLUDE]

# Diverse, family-spanning dry-run: one method per family on one small subject.
DRY = [
    ("fsl_bet4animal", "rabbit"),   # generalist, fast, known-good anchor
    ("ants", "rabbit"),             # registration, slow/orient -> tests --max-axis
    ("nbest", "rabbit"),            # DL w/ largest-CC argmax -> tests empty_prediction
    ("afni_3dskullstrip", "dog"),   # classical
    ("brainmage", "rat"),           # human DL on rodent -> generalization + empty case
    ("pigbet", "pig"),              # pig-specific (user interest)
    ("rs2net", "rat"),              # rat-specific
]


def main() -> None:
    subjects = list(csv.DictReader(SUBJECTS.open(), delimiter="\t"))
    by_species: dict[str, list[dict]] = {}
    import os
    for sub in subjects:
        sub["_sz"] = os.path.getsize(sub["image_path"]) if os.path.exists(sub["image_path"]) else 1 << 60
        by_species.setdefault(sub["species"], []).append(sub)
    for sp in by_species:
        by_species[sp].sort(key=lambda r: r["_sz"])  # smallest first

    # Full scoped sweep: SWEEP_METHODS x every subject.
    sweep = RESULTS / "cells_sweep.tsv"
    idx = 0
    with sweep.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for method in SWEEP_METHODS:
            for sub in subjects:
                idx += 1
                w.writerow([idx, method, sub["species"], sub["gt_tier"],
                            sub["subject_id"], sub["image_path"], sub["gt_path"]])
    print(f"cells_sweep.tsv: {len(SWEEP_METHODS)} methods x {len(subjects)} subjects = {idx} cells")

    # Dry-run: smallest subject of the named species per (method, species).
    dry = RESULTS / "cells_dryrun.tsv"
    j = 0
    with dry.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for method, sp in DRY:
            pool = by_species.get(sp, [])
            if not pool:
                continue
            sub = pool[0]
            j += 1
            w.writerow([j, method, sub["species"], sub["gt_tier"],
                        sub["subject_id"], sub["image_path"], sub["gt_path"]])
    print(f"cells_dryrun.tsv: {j} cells -> {[m for m, _ in DRY]}")

    (RESULTS / "methods_sweep.txt").write_text("\n".join(SWEEP_METHODS) + "\n")
    print(f"methods_sweep.txt: {len(SWEEP_METHODS)} methods (excluded {sorted(EXCLUDE)})")


if __name__ == "__main__":
    main()
