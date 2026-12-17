# No Brains Left Behind: A Cross-Species Benchmark of Brain Extraction Methods

Atharva Shah and Amit Subhash, Indiana University.

Code, protocol and results for a cross-species re-evaluation of brain-extraction (skull-stripping) methods: 36
methods run under one frozen protocol on 2,015 scans from 22 public datasets and eight mammalian species, with
every species claim checked against what the method delivers.

The paper is in [`paper/latex/main.pdf`](paper/latex/main.pdf) and the supplementary information in
[`paper/latex/supplement.pdf`](paper/latex/supplement.pdf).

## Layout

| Path | Contents |
|---|---|
| `PROTOCOL.md` | Frozen evaluation protocol; §10 is the dated log of every deviation (Supplementary Table 4) |
| `benchmark/harness/` | Reorientation battery, scoring (`metrics.py`, `orient.py`), the per-run driver `run_method.py`, method registry |
| `benchmark/methods_grg1/` | One wrapper per method for the reference workstation, plus environment lock files (`locks/`) |
| `benchmark/methods/` | Earlier wrappers and inference scripts the workstation wrappers call |
| `benchmark/protocol/` | Subject lists for the orientation battery and out-of-domain subsets |
| `benchmark/sweep/` | Manifests (`manifests/*.tsv`), the run plan and the scheduler that executed the sweep |
| `benchmark/audit/` | Species-claims audit, evaluation-practice audit and circularity table (Supplementary Tables 5 and 7) |
| `benchmark/analysis/` | All analyses behind the paper; `PRESPECIFIED_TESTS.md` holds the hypotheses fixed before any outcome; results in `out/` |
| `review/extraction.csv` | Catalogue of the 122 published methods behind the literature counts and the coded method priors |
| `paper/` | Manuscript and supplement sources, figure and table scripts, LaTeX build |

## Data

All datasets are public and are cited in the paper's Methods. Images and ground-truth masks are not redistributed here.
Predicted masks, per-run scores and the marmoset pseudo-ground truth are on Zenodo, split by the licence of each
source dataset:

| Record | Contents | Licence |
|---|---|---|
| [10.5281/zenodo.25393410](https://doi.org/10.5281/zenodo.25393410) | Masks for datasets under CC0 / CC BY, per-run scores for every dataset, run tables, marmoset pseudo-ground truth | CC BY 4.0 |
| [10.5281/zenodo.25394248](https://doi.org/10.5281/zenodo.25394248) | Masks for the IXI-derived SynthStrip scans | CC BY-SA 4.0 |
| [10.5281/zenodo.25394592](https://doi.org/10.5281/zenodo.25394592) | Masks for PRIME-DE macaques and Illinois piglets | CC BY-NC-SA 4.0 |

Masks are not redistributed for CC359, LPBA40, Hammersmith n30r95, MRBrainS18, TCGA, dHCP, IBSR, the canine label
map, the NeAt mouse atlas and the UNC-Wisconsin macaques, whose terms do not allow it or do not state it; their scores
are in the first record.

`review/extraction.csv` is provided as-is for reuse. Its `UNVERIFIED` tags and the empty `verified_by` /
`verified_date` columns are fields of the extraction template, left in place for whoever builds on the catalogue
next; anyone reusing it should check entries against the cited sources for their own purposes. The same applies to
the prior coding derived from it (`benchmark/analysis/method_priors_coded.csv`).

## Reproducing

Python 3.11 with numpy, scipy, nibabel, pandas and matplotlib runs the harness and analyses
(`benchmark/methods_grg1/locks/bex-harness.txt` pins the exact versions). Each method needs its own environment;
the lock files record them, and `benchmark/methods_grg1/_grg1_env.sh` sets tool locations through environment
variables (`BEXM`, `CONDA_ROOT`, `FREESURFER_HOME`, `BEXREPO`).

1. Build manifests from the downloaded datasets: `benchmark/sweep/make_manifests.py`.
2. Run methods: `benchmark/harness/run_method.py` for one method and subject, or
   `benchmark/sweep/scheduler.py --plan benchmark/sweep/plan.json --control control.json` for the full sweep.
3. Analyses, from `benchmark/analysis/`: `aggregate_v2.py`, `battery_v2.py`, `so3_ceiling.py`,
   `conventions_v2.py`, `transfer_matrix.py`, `assumption_failure.py`, `downstream_summary.py`,
   `claims_vs_delivered.py`, `a1_sensitivity.py`. Each script documents its inputs and outputs (`--help`); they
   locate the repository from their own path (override with `BEX_REPO`).
4. Paper: `paper/build_paper.sh` regenerates figures, tables and the Word files; `paper/build_latex.py` builds the
   PDFs.

Seeds are fixed (12345). Every analysis in `benchmark/analysis/out/` can be regenerated from the per-run scores.

## Licence

Code is released under the MIT licence (`LICENSE`). Datasets and the methods evaluated keep their own licences.

## Citation

Shah A, Subhash A. No Brains Left Behind: A Cross-Species Benchmark of Brain Extraction Methods. Preprints.org
(2026).
