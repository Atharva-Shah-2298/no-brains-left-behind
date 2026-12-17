"""Build a species-AWARE, fairly-configured cell list for the sweep.

Each method runs only on species for which it has a valid configuration:
- species-agnostic generalists and human tools (no species knob) run on all 4
  species (human tools are the cross-species generalization test);
- bet4animal runs on all 4 with the correct -z preset (handled in its wrapper);
- registration tools (ants/atlasbrex) need a per-species template -> pig/rat only,
  and are emitted to a SEPARATE file so they can launch once templates are ready;
- BEN runs only where a species checkpoint exists (rat among the current 4);
- species-specific tools run on their own species only.
NHP tools (nbest/animalwarper/rhemap/nhp/preemacs) and mouse tools have no target
species in the current manifest and are excluded (they run when macaque/mouse land).
"""
from __future__ import annotations

import csv
from pathlib import Path

RESULTS = Path("/N/scratch/atsubhas/brain-extraction-methods/results")
ALL4 = ["pig", "rat", "rabbit", "dog"]

# method -> applicable species in the current manifest
APPLIC: dict[str, list[str]] = {
    # species-agnostic / correctly-configured generalists (all 4)
    "synthstrip": ALL4, "pumba": ALL4, "afni_3dskullstrip": ALL4,
    "fsl_bet4animal": ALL4,  # per-species -z preset set in the wrapper
    # human-trained tools: run on all 4 as the generalization test (no species knob)
    "bse": ALL4, "deepbrain": ALL4, "deepmri": ALL4, "bet2": ALL4,
    "brainchop": ALL4, "robex": ALL4, "fastsurfer": ALL4, "fsl_bet": ALL4,
    "hdbet": ALL4, "evac": ALL4, "deepbet": ALL4, "brainmage": ALL4,
    # DL with a matching species checkpoint (rat CAMRI T2w among the 4)
    "ben": ["rat"],
    # species-specific tools -> their own species
    "rs2net": ["rat"], "camri": ["rat"], "aidamri": ["rat"], "samson": ["rat"],
    "sherm": ["rat"], "pigbet": ["pig"],
}
# Registration tools: only combinations with a verified whole-head template AND a
# pipeline that runs. ants+rat works (SIGMA normalized template, Dice 0.93). ants+pig
# excluded (pig atlases are brain-only; a template from test subjects would leak).
# atlasbrex excluded everywhere (no pig template; FNIRT stalls on anisotropic rat data).
REGISTRATION = {"ants": ["rat"]}


def rows_for(applic: dict[str, list[str]], subjects: list[dict]) -> list[list]:
    out: list[list] = []
    idx = 0
    for method, species_list in applic.items():
        for sub in subjects:
            if sub["species"] not in species_list:
                continue
            idx += 1
            out.append([idx, method, sub["species"], sub["gt_tier"],
                        sub["subject_id"], sub["image_path"], sub["gt_path"]])
    return out


def write(path: Path, rows: list[list]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerows(rows)


def main() -> None:
    subjects = list(csv.DictReader((RESULTS / "subjects.tsv").open(), delimiter="\t"))
    main_rows = rows_for(APPLIC, subjects)
    reg_rows = rows_for(REGISTRATION, subjects)
    # reindex reg rows from 1 (separate array)
    reg_rows = [[i + 1] + r[1:] for i, r in enumerate(reg_rows)]
    write(RESULTS / "cells_sweep2.tsv", main_rows)
    write(RESULTS / "cells_registration.tsv", reg_rows)
    from collections import Counter
    print(f"cells_sweep2.tsv: {len(main_rows)} cells, {len(APPLIC)} methods")
    print("  per species:", dict(Counter(r[2] for r in main_rows)))
    print(f"cells_registration.tsv (ants/atlasbrex, pending templates): {len(reg_rows)} cells")


if __name__ == "__main__":
    main()
