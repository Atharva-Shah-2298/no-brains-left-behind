"""Build the COMPREHENSIVE cell list: every method on every animal.

Design: a full method x species generalization matrix. Each method runs on all
four animals (pig/rat/rabbit/dog) EXCEPT where the method REQUIRES a per-species
resource we cannot supply without misconfiguration:
  - ants, ben: run only where a species template/checkpoint exists (rat among the 4;
    macaque later). Running them with the wrong-species template/weights is the
    artifact we already fixed, so we do not.
  - atlasbrex, animalwarper, rhemap: registration methods needing a per-species
    whole-head template; only the macaque (NMT) template exists, so on the current
    animals they would be a macaque-template artifact -> excluded here, run on macaque
    when it lands. (atlasbrex additionally fails on anisotropic rat data.)
Everything else (foundation, human tools, and every species-specific / NHP / mouse
DL model) runs on all four animals: those have a fixed model or a settable preset,
so cross-species runs are a fair out-of-distribution generalization test, not a
misconfiguration. bet4animal/ben pick the correct preset/checkpoint via BEX_SPECIES.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

RESULTS = Path("/N/scratch/atsubhas/brain-extraction-methods/results")
ALL4 = ["pig", "rat", "rabbit", "dog"]

# every method with a runnable wrapper
ALL_METHODS = [
    "atlasbrex", "ants", "nbest", "fsl_bet4animal", "ben", "pumba", "synthstrip",
    "animalwarper", "rhemap", "nhp", "preemacs", "rs2net", "camri", "aidamri",
    "samson", "munet", "mbe", "antspynet", "antsxmouse", "spmmouse", "bse",
    "deepbrain", "deepmri", "bet2", "brainchop", "robex", "afni_3dskullstrip",
    "fastsurfer", "fsl_bet", "hdbet", "evac", "deepbet", "brainmage", "pigbet",
    "sherm", "monstr", "bidirectional",
]
# registration methods requiring a per-species template we lack -> excluded here
EXCLUDE_NO_TEMPLATE = {"atlasbrex", "animalwarper", "rhemap"}
# methods with a species-specific resource valid only for rat among the current 4
RAT_ONLY = {"ants", "ben"}


def applicable(method: str) -> list[str]:
    if method in EXCLUDE_NO_TEMPLATE:
        return []
    if method in RAT_ONLY:
        return ["rat"]
    return ALL4


def main() -> None:
    subjects = list(csv.DictReader((RESULTS / "subjects.tsv").open(), delimiter="\t"))
    by_species: dict[str, list[dict]] = {}
    for s in subjects:
        by_species.setdefault(s["species"], []).append(s)
    rows: list[list] = []
    idx = 0
    for method in ALL_METHODS:
        for sp in applicable(method):
            for s in by_species.get(sp, []):
                idx += 1
                rows.append([idx, method, s["species"], s["gt_tier"],
                             s["subject_id"], s["image_path"], s["gt_path"]])
    with (RESULTS / "cells_full.tsv").open("w", newline="") as fh:
        csv.writer(fh, delimiter="\t", lineterminator="\n").writerows(rows)
    active = [m for m in ALL_METHODS if applicable(m)]
    print(f"cells_full.tsv: {len(rows)} cells, {len(active)} methods active")
    print("  per species:", dict(Counter(r[2] for r in rows)))
    print("  excluded (no species template):", sorted(EXCLUDE_NO_TEMPLATE))
    print("  rat-only (species template/checkpoint):", sorted(RAT_ONLY))


if __name__ == "__main__":
    main()
