#!/usr/bin/env bash
# Build figures, tables, supplement.md and the Word files from paper/*.md (PDFs: build_latex.py). Run on grg1.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/miniconda3/envs/bex-harness/bin/python
PANDOC=${PANDOC:-$HOME/bex-grg1/tools/pandoc-3.6.4/bin/pandoc}   # needs pandoc >= 2.11 for --citeproc
$PY make_figures.py > /dev/null
$PY make_tables.py
cat ../references.bib extra_refs.bib > references_paper.bib
[ -s nature.csl ] || curl -sfL -o nature.csl \
  https://raw.githubusercontent.com/citation-style-language/styles/master/nature.csl

# Supplement: tables S1-S3 from make_tables.py, S4 = PROTOCOL.md section 10 verbatim
{
  cat <<'EOF'
---
title: "Supplementary Information"
subtitle: "No Brains Left Behind: A Cross-Species Benchmark of Brain Extraction Methods"
geometry: "landscape, margin=1.5cm"
fontsize: 8pt
mainfont: "Arimo"
---

# Supplementary Table 1. Datasets

Scored scans per species, dataset and contrast with gold or silver ground truth (survey-tier data were not scored).
Marmoset T1- and T2-weighted scans of the same 19 animals are listed separately.

EOF
  cat tables/S1_datasets.md
  cat <<'EOF'

# Supplementary Table 2. Methods

Role, family, species claimed by the authors, version and skipped species. Per-species presets are declared in
`benchmark/harness/registry_grg1.py`.

EOF
  cat tables/S2_methods.md
  cat <<'EOF'

# Supplementary Table 3. Claimed method–species pairs

Every explicit (validated, stated, species preset) and generic claim on its species' primary test set in standard
orientation; Supplementary Table 5 gives the quoted source of each claim. Dice: mean with failures as 0. 90°/180°
success: mean share of the 24 lossless reorientations with Dice ≥ 0.8, over all rotation-battery subjects and over
only the subjects whose upright mask is usable (the value used in Fig. 3b and the text). Oblique success: mean share
of the interpolation-valid oblique rotations with Dice ≥ 0.8. Rotation subjects: battery subjects (of which with at
least one valid oblique orientation); blank: no rotation-battery cells. Circularity audit: statuses of the scored
subjects (none: audited independent; unknown: training data not public; proven/suspected: guarded).

EOF
  cat tables/S3_claims.md
  printf '\n# Supplementary Table 4. Protocol deviations\n\nVerbatim from PROTOCOL.md §10.\n\n'
  awk '/^## 10\. Deviations log/{f=1; next} f' ../PROTOCOL.md
  printf '\n# Supplementary Table 5. Species claims audit\n\nEvery non-`none` claim with its verbatim quote and source (`benchmark/audit/claims_audit.csv`). validated: quantitative evaluation on the species in the method paper; stated: paper or documentation says the tool is for the species; species_mode: documented species preset, flag, checkpoint or template; generic: only a statement such as "any species" covers it.\n\n'
  cat tables/S5_claims_audit.md
  printf '\n# Supplementary Table 6. Explicit claims per dataset\n\nEvery explicit claim scored separately on each dataset of its species primary test set (unguarded subjects; mean Dice with failures as 0). Claims the pre-run registry did not declare (for example the NHP U-Net on human) were run on the out-of-domain subset of ten subjects per dataset, so their scan counts are smaller.\n\n'
  cat tables/S6_claims_by_dataset.md
  printf '\n# Supplementary Table 7. Evaluation practice of the 36 benchmarked methods\n\nFrom each method paper or official documentation, with verbatim quotes (`benchmark/audit/eval_audit.csv`; quotes truncated to 220 characters here).\n\n'
  cat tables/S7_eval_audit.md
} > supplement.md

# PDFs come from build_latex.py (latex/main.pdf, latex/supplement.pdf); pandoc only writes the editable Word files
"$PANDOC" manuscript.md --citeproc -o manuscript.docx
"$PANDOC" supplement.md -o supplement.docx
ls -la manuscript.docx supplement.docx
