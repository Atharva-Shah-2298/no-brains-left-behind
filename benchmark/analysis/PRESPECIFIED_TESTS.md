# Pre-specified tests: encoded assumptions → measured failures (EXECUTION_PLAN 5.1)

**Written 2026-12-10T09:06:44Z (UTC, grg1 `date -u`), before any outcome used here existed or was viewed.**

State of the evidence at writing time (checked on grg1):
- `~/bex_results/` had just been created by the starting grg1 sweep and held 2 raw CSVs. Neither was opened
  by the author of this document. No battery-mode (orientation) output and no out-of-domain animal outcome existed.
- The v1 human raw files (`benchmark/results/raw*`) exist and were analysed before (human-only, no animal or
  out-of-domain cells). They cannot inform tests (a)–(c): (a) needs per-method battery drops across all methods,
  (b) needs out-of-domain animal cells, (c) needs all methods.
- The prior coding was frozen in `method_priors_coded.csv` by `code_priors.py`. That script reads only
  `review/extraction.csv`, the crosswalk and the registry, never any outcome.

Frozen inputs (sha256):

| file | sha256 |
|---|---|
| review/extraction.csv | 7ae96e1edc81c255542eb8713cfbf2e780c1a712a0e5417d3f1f360cf4f703c0 |
| benchmark/analysis/method_crosswalk.csv | ae054851d540d97c3bc8f52ea02bce02fddadbf7c902d7a0b0a2f3de514d6a0d |
| benchmark/analysis/method_priors_coded.csv | ee0c43cfc503e24f84a770a245b0b1befa2c26d6561fe1b94c28685076b16007 |
| benchmark/protocol/battery_subjects.tsv | b9ee017a49cd083d83183054541eb15969350da38a0596c01e3bcd45ef8dc792 |
| benchmark/audit/circularity_table.csv | cc865feef2fe1811c4bb37cde5cbc0b91ec46b26ce44aa72694007ecc413dfe2 |
| PROTOCOL.md (v1.0) | 60af3cd019be0cd97db03c2dbc6232d85d386c71d33ccb7c9dded488649eb2d6 |
| benchmark/harness/registry_grg1.py | 10b755420940f1d9ee029c78d11df6e91da6b3e3f640458354b06c0fb49fc201 |

Repository HEAD at writing: `5e7a2cc` (branch human-benchmark). Tests are implemented in `assumption_failure.py`.
Any change to this file after the timestamp has to be appended as a dated amendment below, with its reason.
Existing text is never edited.

---

## 0. Common rules

- **Unit of analysis:** the method (36 registry methods; `mindgrab` = raw alias `brainchop`). In (b) the unit is the
  (method, out-of-domain target species) pair. Per-cell data are summarised to the unit before testing, so
  there is no pseudo-replication across subjects.
- **Cells used:** standard orientation, PROTOCOL §5 statuses. Cells with `circularity_guard`
  (proven/suspected in `circularity_table.csv`) are excluded. Survey-tier GT is excluded. Gold and silver are
  both used, and tier is reported. Species with fewer than 10 subjects contribute to descriptive tables only.
- **Failure handling:** intent-to-treat (ITT, PROTOCOL §6). A failed cell (`failed_crash|timeout|empty`) has Dice 0.
  `skipped_by_design` and `infra_missing` cells are excluded, not imputed.
- **Prior coding (frozen):** the first word of the `prior_*` field, after any leading `UNVERIFIED:` is removed,
  gives yes/no/partial/na/unknown. Pose strength: 0 = no; 1 = partial, or "yes" without a hard-pose keyword
  (augmentation-limited or slice-wise only); 2 = "yes" with a hard-pose keyword (registration, mandatory
  reorientation or conforming, template/atlas alignment). The exact regex is in `common.POSE_HARD`. Methods coded
  `unknown` are excluded from that test. Frozen group sizes: pose yes 30 / no 2 / unknown 4; pose strength 0: 2,
  1: 11, 2: 19, unknown: 4; intensity yes 21 / no 4 / unknown 11.
- **Minimum evaluable:** a method enters a test only if its outcome rests on ≥5 evaluable cells. If a group
  has <3 methods, the test is reported descriptively, without a p-value.
- **Multiplicity:** the three primary tests (a1, b1, c1) form one Holm family at α = 0.05. Secondary and
  sensitivity tests are reported with unadjusted p and labelled exploratory.
- **Effect sizes:** Cliff's δ with a 2,000-resample method-level bootstrap 95% CI for group comparisons, and
  Spearman ρ with a bootstrap 95% CI. Seed 12345.
- **Sensitivity (all tests):** (i) priors whose field was `UNVERIFIED` are recoded unknown; (ii) all species are
  used instead of in-domain species only, where (a) and (c) default to in-domain; (iii) guarded cells are
  included.

## (a) Pose prior → orientation fragility

**Hypothesis Ha.** Methods that encode a hard pose assumption lose more Dice under reorientation than methods
that do not.

- **Outcome per method:** the median, over battery-subset subjects of the method's in-domain species, of
  `drop = Dice(standard) − min Dice over the 72 battery orientations` (48 axis + 24 SO(3), ITT so a failed
  orientation counts as Dice 0). Only subjects whose standard-orientation cell is `ok` count. A method with no
  in-domain battery subject uses all species (flagged).
- **a1 (primary):** one-sided Mann-Whitney U, pose_strength = 2 (hard) vs 0–1 (soft or none); H1: hard > soft/none.
  This is primary rather than yes vs no because the frozen coding has only 2 "no" methods (fsl_bet,
  deepbrain). That group size was known from the coding alone, before any outcome.
- **a2 (secondary):** Spearman ρ between pose_strength (0, 1, 2) and drop, one-sided ρ > 0.
- **a3 (descriptive):** pose yes vs no, medians only (n_no = 2 < 3).
- **Secondary outcomes:** success rate (Dice ≥ 0.8 over orientations) and angle at half-failure, using the same
  grouping as a1.

## (b) Training-species distance → out-of-domain drop

**Hypothesis Hb.** The further an out-of-domain target species is from the species a method was built for, the
larger the method's Dice drop.

- **Built-for species** = the registry `claimed` species (the authors' claim, declared before running). Methods that
  claim every species (pumba) have no out-of-domain pairs and drop out.
- **Drop per (method m, target species t):** `D_in(m) − D_t(m)`, where `D_in(m)` = median over the method's
  in-domain datasets of the dataset-median ITT Dice, and `D_t(m)` = median over species-t datasets of the
  dataset-median ITT Dice. A pair needs ≥5 evaluable cells on each side.
- **Phylogenetic distance:** min over claimed species c of the divergence time between t and c (Myr), from the
  table below. Values are rounded TimeTree 5 medians (Kumar et al. 2022, Mol Biol Evol 39:msac174). Before
  unblinding they are re-checked against timetree.org. Only the ranks enter the test, and corrections are
  logged as amendments.

  | pair | Myr |
  |---|---|
  | rat–mouse | 13 |
  | human–macaque | 29 |
  | human–marmoset, macaque–marmoset | 43 |
  | pig–dog | 76 |
  | rodent (rat/mouse)–rabbit | 82 |
  | primate (human/macaque/marmoset)–rodent/rabbit | 87 |
  | Euarchontoglires (primates, rodents, rabbit)–Laurasiatheria (pig, dog) | 94 |
  | same species | 0 |

- **Brain-size distance:** min over claimed species c of |ln(V_t / V_c)|. V_t = median GT brain volume (ml)
  measured on species t's benchmark datasets. V_c is a fixed reference: human 1200, macaque 90, marmoset 8,
  rat 2.3, mouse 0.45, pig 100, rabbit 10, dog 80 ml.
- **b1 (primary):** Spearman ρ(phylogenetic distance, drop) over (m, t) pairs, one-sided ρ > 0. The p-value comes
  from a within-method permutation (10,000 permutations, seed 12345): distances are shuffled among each method's
  own target species, so between-method differences in baseline are held fixed.
- **b2 (secondary):** the same with brain-size distance.
- **b3 (secondary):** partial Spearman of drop on phylogenetic distance, controlling for brain-size distance.
- **Descriptive:** the full (method family × target species) transfer matrix, from `transfer_matrix.py`.

## (c) Intensity prior → boundary-tail failures (FOV / neck / leak)

**Hypothesis Hc.** Methods that encode an intensity prior have more catastrophic boundary failures than methods
trained or designed for intensity invariance.

- **Tail event per ok cell:** `nHD95 = HD95 / ∛(GT volume) > 0.10`. In adult humans this is ≈10.6 mm, which a
  neck or FOV leak exceeds and an ordinary boundary disagreement does not.
- **Outcome per method:** tail rate = tail events / ok cells, in-domain unguarded cells.
- **c1 (primary):** one-sided Mann-Whitney U, intensity_prior yes vs no; H1: yes > no. The frozen group sizes are
  21 vs 4.
- **c2 (secondary):** the tail is redefined as HD95 above the dataset's 90th percentile, pooled over all methods
  (the PROTOCOL §8 review threshold).
- **c3 (secondary, when QC exists):** rate of QC failure-mode tags `FOV/neck` or `leak` among reviewed cells
  (`qc/` decisions), with the same grouping.
- **c4 (secondary):** the ITT version, where a failed cell counts as a tail event.

## Interpretation, fixed in advance

- A primary test supports its hypothesis if it is significant after Holm and its effect is in the predicted
  direction. Small samples (n_methods ≈ 30) make non-significance uninformative, so a non-significant result
  is reported as "not detected", with the CI.
- With 2 "no-pose" and 4 "no-intensity" methods, a "no" group is effectively a handful of named tools. Results
  are presented per method, next to the test, so the reader can see which tools drive any effect.
- Analyses not listed here are exploratory and labelled so in the paper.

## Amendments

(none)
