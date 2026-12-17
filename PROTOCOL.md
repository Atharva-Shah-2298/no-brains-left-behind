# Evaluation protocol v1.0 (frozen 2026-12-10)

Applies to every species, dataset and method in the re-evaluation. Any deviation is listed in
§10 with a reason. Numbers in the manuscript come only from runs that satisfy this protocol.

## 1. Units of analysis
- **Cell** = (method, subject, orientation). **Subject** = one scan session with one GT mask.
- **Dataset** = one source with one GT convention. Results are reported per dataset first,
  then pooled per species with dataset as a stratum (never pool across GT conventions silently).

## 2. Ground truth
| Tier | Definition | Use |
|---|---|---|
| gold | manual delineation, or automatic mask fully corrected by an expert | headline results |
| silver | tool-derived mask with documented visual QC (incl. our QC-verified pseudo-GT) | reported, labelled silver; never mixed into gold aggregates |
| survey | atlas/template-derived or registration-propagated | not benchmarked; catalogue/context only |

Every dataset records: GT source, tier, convention (CSF/dura included, brainstem cut level,
cerebellum, olfactory bulb), voxel size, space (native vs atlas-aligned).
Post-hoc GT changes (e.g. Mindboggle dilation) are reported as a sensitivity analysis with both
versions; the pre-change version is never discarded.

## 3. Inputs and orientation
- **Standard orientation:** the image as distributed, reoriented to the closest RAS axis frame
  (no resampling). All accuracy metrics are computed here.
- **Orientation battery:** 48 axis-aligned signed permutations + 24 SO(3) rotations (fixed seed,
  identical across species), each mapped back to the input grid before scoring (round-trip
  validated: axis min Dice 1.0, SO(3) ≥0.97 on phantoms).
- **Battery subset:** min(all, 10) subjects per dataset, chosen by fixed seed before any run;
  the subject list is committed. Battery results are reported only on this subset, never
  mixed with standard-orientation-only subjects.

## 4. Methods and configuration
- Per-species presets are declared before running (`registry_grg1.py`), taken from the method's
  documentation (e.g. bet4animal `-z`, BEN species checkpoint, species template for
  atlas methods). **No parameter is tuned on test subjects.**
- Every run logs version, container digest / env lockfile, weight SHA-256, runtime, device.
- Every method is run on every species. Each cell is tagged `in_domain` (species claimed by the
  authors) or `out_of_domain` (human_baseline tools on animals, specialists off their species).
  Headline in-domain rankings use `in_domain` cells; transfer analyses use both. A cell is
  `skipped_by_design` only when the run is physically impossible (e.g. hard input-size limit,
  mandatory species template unavailable), with the reason recorded; it is shown as such, not as 0.

## 5. Outcomes
**Status per cell:** `ok`, `failed_crash`, `failed_timeout` (cap 3 h CPU / 1 h GPU),
`failed_empty` (mask < 1% of GT volume), `skipped_by_design`, `infra_missing`.

**Metrics (ok cells, standard orientation):**
- Overlap: Dice, Jaccard.
- Boundary: HD95 and ASSD in mm and in GT voxels; NSD at τ = 1 and 2 GT voxels
  (species-adaptive). Cross-species comparisons use HD95 / ∛(GT volume).
- Error type: sensitivity, specificity (within the image FOV), predicted/GT volume ratio,
  absolute volume error %.
- Runtime (wall-clock, device recorded).

**Orientation outcomes (battery subset):** standard-orientation Dice, mean and worst Dice over
the 72 orientations, drop = standard − worst, success rate (Dice ≥ 0.8), angle at half-failure.

## 6. Aggregation and statistics
- Failure rate = non-ok / attempted (excluding `skipped_by_design`, `infra_missing`).
- Accuracy on successes: **median + IQR** primary; mean with 2,000-resample bootstrap 95% CI on
  every metric. Secondary intent-to-treat view: failed cells scored Dice 0, HD95 = image diagonal.
- Per dataset: Friedman on methods with complete data → paired Wilcoxon, Holm-corrected;
  effect size Cliff's δ.
- Ranking stability: 2,000 subject bootstraps → rank distributions; Kendall τ between rankings
  under Dice, HD95, NSD and failure-adjusted Dice.
- Common subject set: intersection over methods with ≥90% coverage; low-coverage methods
  reported separately on their own subjects.
- Minimum n: a species is in quantitative results only with ≥10 subjects (gold or silver);
  fewer → qualitative case study.

## 7. Circularity (train-on-test)
- For each method × dataset: training/validation data from primary sources →
  `proven` / `suspected` / `none` / `unknown`, with citation (`audit/CIRCULARITY_*.md`).
- GT derived from a benchmarked tool (e.g. PRIME-DE masks from the Wang U-Net) counts as
  `proven` for that tool.
- `proven` and `suspected` cells carry `circularity_guard` and are excluded from headline
  rankings; reported in a separate panel (this is a result, not a nuisance).

## 8. QC
- Overlay for every ok cell at standard orientation; reviewers rate good / bug / gt-issue and tag
  failure mode (leak, missed tissue, off-brain, FOV/neck, orientation, empty).
- Review set: all cells with Dice < 0.90 or HD95 above the dataset's 90th percentile, plus a
  random 5% of the rest. Decisions committed as CSV.
- Inter-rater: second rater on 100 overlays stratified by species; Cohen's κ reported.

## 9. Downstream consequence
Skull-stripped images (each method, and GT) registered to the species template (ANTs SyN,
fixed parameters); label transfer accuracy against manual labels (LPBA40, Mindboggle DKT) and
brain-volume error. The GT-mask run is the reference.

## 10. Deviations log
| Date | Item | Deviation | Reason |
|---|---|---|---|
| 2026-12-10 | §2 GT | Probabilistic/non-binary GT (CC359 STAPLE maps, 124/125 NFBS) binarized at > 0.5, as in v1 (`run_method.py`, `metrics.py`) | clarification; was implicit |
| 2026-12-10 | §2 GT | Mindboggle `MB_Colin27-1` excluded: its mask covers 98.7% of the FOV (7,014 ml) | GT defect, found by pairing audit before any v2 run |
| 2026-12-10 | §2 GT | MRBrainS18 mask = union of manual labels (intracranial-volume convention); released `T1_mask` is a head mask and is not used | GT convention; reported separately, never pooled with brain-only conventions |
| 2026-12-10 | §2 GT | Marmoset NA216 pseudo-GT parameters v1 superseded by v2 before any QC or method output (v1 systematically removed ~1 ml cortical rim) | construction error caught from volume statistics |
| 2026-12-10 | §3 orientation | v1 harness fed images as distributed (axis_00 = raw array) instead of the closest-RAS frame. v2 adds `run_method.py --standard ras` (exact axis permutation/flip of image + GT, no resampling; mask saved back on input grid) and uses it for every v2 cell; default stays native for v1 reproducibility | implementation did not match §3; caught before v2 headline runs. v1 (native) vs v2 (RAS) differences on non-RAS datasets reported as a header-orientation effect |
| 2026-12-10 | §3 battery | Battery = 36 orientations (the 24 proper axis rotations of the cube + 12 SO(3) rotations, fixed seed) instead of 48 axis + 24 SO(3); 5 subjects per dataset drawn by fixed seed from the frozen 187; methods with median ≤ 5 min/cell on all 5, slower methods on 3 of those 5 (Slurm) | full battery costed at 530–1,445 days on available compute (`benchmark/sweep/SCOPE_OPTIONS.md`); reflections (improper orientations, e.g. header left–right flips) excluded and stated as an untested failure mode |
| 2026-12-10 | §4 out-of-domain | Out-of-domain cells run on 10 subjects per dataset (fixed seed); in-domain cells on all subjects | full out-of-domain sweep costed at 84–228 days |
| 2026-12-10 | §5 timeouts | Futility rule: after 3 consecutive timeouts of one method on one dataset, remaining cells of that method × dataset are recorded `failed_timeout_systematic` and not run | avoid spending compute on known failures; reported as a result |
| 2026-12-10 | §4 presets | Species without a documented preset use the closest-size documented preset (AFNI: mouse→rat, rabbit→marmoset, pig/dog→monkey; bet4animal same for rabbit/dog); CAMRI resample size scaled by brain volume for non-rat species (our rule, not the tool's) | declared before any scored run; listed in `registry_grg1.py` |
| 2026-12-10 | §4 configuration | ANTs `antsBrainExtraction.sh` defaulted to `-u 1` (clock-seeded random initialisation): repeat runs of one macaque cell gave Dice 0.63–0.68 against each other's reference. Even with `-u 0`, multi-threaded ITK runs differ (2,312 voxels at 3 threads), and the thread count changes the answer (same cell: Dice 0.588 at 1 thread vs 0.806 at 3). v2 uses `-u 0` + 1 ITK thread (`BEX_ANTS_THREADS=1`; bit-identical repeats); all v2 ANTs cells use it; v1 human ANTs kept as historical. Seed and thread sensitivity quantified separately (`benchmark/slurm/ANTS_STOCHASTICITY.csv`) | reproducibility; found by the grg1-vs-Slurm equivalence test before the bulk ANTs run |
| 2026-12-10 | §5 timeouts | Slurm units run before software moved to squashfs images (cutoff 2026-12-11 08:31:42 EST, commit 1190a89) ran under Slate filesystem starvation (TF/numpy imports 200 s to >10 min; units in uninterruptible I/O wait at 0.2% CPU; AFNI wall up to 30× its CPU time). Every Slurm timeout / futility-skip outcome from that period (18,381 units; 534 futility markers, 231 + 303 over two resets) was discarded and re-queued, including raw CSVs holding timeout rows; `ok`/`failed` outcomes kept, since results are bit-identical regardless of speed (equivalence test; squashfs equivalence job 13450664). Moved markers and CSVs archived in `_slurm/_reset_20261210/` and `_slurm/_reset_20261211/` | a timeout is a property of the method only when the hardware is not starved; the 3 h cap (§5) is unchanged |
| 2026-12-11 | §3 compute | GPU methods may run on Slurm GPUs (Quartz H100, Big Red 200 A100) after a per-model equivalence test vs the grg1 RTX A6000 (≥ 3 cells per method). GPU kernels differ across architectures, so masks are not bit-identical: a method is released for a GPU model only if every test cell has the same outcome and \|ΔDice\| ≤ 1e-3; observed max \|ΔDice\| H100 1.7e-4 (munet), A100 8.3e-4 (synthstrip, one rat cell), most ≤ 6e-5, fastsurfer/mindgrab exact. camri, hdbet, synthstrip and ben also differ run-to-run on grg1 itself (up to 46 voxels, ΔDice ≤ 1e-4); nbest stays on grg1. Per-cell GPU model recorded in the Slurm ledger (`gpu_model`) | throughput (grg1's single GPU was the bottleneck: ~3,860 GPU-hours pending); `benchmark/slurm/equivalence/GPU_EQUIVALENCE.md` |
| 2026-12-12 | §5 resources | Per-cell memory cap of 120 GB (proportional set size of the method's whole process tree, sampled every 5 s by `run_method.py`): a run above it is killed and recorded as a failure with error `memory_cap: …`. grg1, the reference workstation, has 125 GB RAM, and no grg1 cell has used more than 65 GB; Slurm nodes have 240–256 GB, so without a cap a method could succeed on a cluster and fail on the reference machine. Slurm worker jobs 13456204 and 9439062 (and 9434979, 9427467 before the squashfs cutoff) had cgroup OOM kills: spmmouse (up to 221 GB) and SHERM (up to 239 GB) on out-of-domain macaque/human images exceeded their declared 10/56 GB, and the kernel killed processes of whichever cells were running. All 3,368 failed outcomes of those jobs (spmmouse 1,367, AIDAmri 954, FreeSurfer watershed 715, ANTs 141, SHERM 76, AFNI 74, animal_warper 25, 10 registrations, 6 others) and their 365 timeouts (a cgroup at its memory limit thrashes; animal_warper 177, SHERM 116, spmmouse 41, bet2 11, others 20), with the 20 futility stops those timeouts triggered, were discarded and re-queued under the cap; declared RAM for packing raised to measured peaks (`benchmark/slurm/resources.json`). The same pass found 9,427 Slurm timeout markers written before the 2026-12-11 cutoff that the earlier resets had missed (those resets selected on a ledger status column that 2026-12-10 ledgers lack; their CSVs had been moved, so the cells were stuck incomplete); they were discarded and re-queued as the 2026-12-10 row prescribes. Archive: `_slurm/_reset_20261212/`, `_reset_20261212b/` (Slate) and `~/bex_results/_reset_20261212*/` (grg1), selection by `benchmark/slurm/void_infra.py` | an outcome must depend on the method and the input, not on the node size or on which other cells shared the node; found from Slurm `OUT_OF_MEMORY` job states and "Killed" in failed rows |
| 2026-12-12 | §5 timeouts | mindgrab on Slurm GPUs: slow runs came in simultaneous bursts across nodes (500–900 s at ~0% CPU on Slurm vs ≤ 213 s for every grg1 run; no other method slowed in those windows): 8 timeouts and a futility stop (37 skipped units) in MRBrainS18/IBSR_v2, then 9 more and a stop (107 skipped) in primede. Copying its env to node-local disk did not stop them. The remaining shared, read-write input was brainchop's model cache, bound from Slate and rewritten (`optimizations.json`) by every run on every node. All 161 units were discarded (`_slurm/_reset_20261212c/`, `_reset_20261212d/`); mindgrab was withdrawn from Slurm and runs on grg1 (reference hardware) again; GPU jobs now get a job-local copy of the cache (`_quartz_env.sh`). Nine units with zero-byte done markers or part CSVs (lost writes on Slate) were re-queued as well | a timeout must come from the method, not from the shared filesystem |
| 2026-12-13 | §5 resources | Two more groups of infrastructure-caused outcomes re-run. (1) 381 battery orientation units of fast CPU methods were recorded `ok` but their per-orientation CSVs were lost: the 2026-12-11 reset moved whole per-cell part directories while workers were still writing into them. Their markers were withdrawn and the units re-run (no result of these units had been used). (2) Five more Slurm tasks ended in cgroup OOM kills: 4 of 48 tasks of a 140 GB worker shape, and one 240 GB task (13479706_1). Their 148 non-`ok` outcomes and one futility stop they triggered were discarded and re-queued under the 2026-12-12 rule. | infrastructure, not method outcomes |
| 2026-12-14 | §2 GT, §8 QC | Marmoset NA216 pseudo-GT (v2, frozen 2026-12-10) promoted from survey to silver for the 19 of 20 candidates that passed QC; sub-414 was graded minor_edit, is not edited, and stays survey. QC differs from MASK_PLAN step 6. (1) Format: Atharva rated each mask variant (noshell, withshell) as its own card with one outline on T2WI/T1WI montages, in a local click-through page (`na216_qcclick.py`); good / fixable / bad. The variant labels were blinded as A/B in seeded random order. Per subject, the higher-rated variant was taken, a tie went to noshell (the protocol brain definition), and the ratings mapped to accept / minor_edit / reject. All 20 resolved to noshell. (2) Repeatability: the 5 blind duplicates were rated in the same session, not ≥ 7 days later. 4 of 5 were identical; sub-414 noshell was fixable on first view and good on repeat. No method output was shown during QC. The sweep's marmoset cells were scored against the survey mask; the 1,367 raw cells of accepted subjects were re-scored from the saved predicted masks with harness `metrics.all_metrics` (`analysis/marmoset_silver.py`, no method re-run; originals in `raw_grg1/_survey_scored_20261214/`). The pseudo-GT sits on the shared T1WI/T2WI header, so the 0.06 mm label-origin offset of IDs 001–216 no longer applies. T2WI cells get their own manifest (`na216_T2w`). As fixed in MASK_PLAN §2.1 before QC, the atlas-registration extractors (ants, animalwarper, atlasbrex, spmmouse) are marked `suspected` on marmoset and excluded from headline rankings | D2 plan step 6–7; click format at the rater's request; same-session repeat for speed |
| 2026-12-17 | §4 claims (analysis) | The claimed-versus-delivered analysis (exploratory, added after unblinding) defines a claim from a source-quoted audit of each method's paper and documentation (`benchmark/audit/claims_audit.csv`: validated / stated / species preset / generic / none, verbatim quote + source), not from the registry `claimed` field. The registry is unchanged and still defines in-domain summaries and the pre-specified tests (a)–(c). The audit removed 11 registry pairs whose support was only generic (ANTs non-human ×6, PUMBA pig/rabbit/dog, SAMson rat, @animal_warper marmoset) and added 5 (@animal_warper mouse, skull-stripper rat, CAMRI mouse, NHP U-Net human and marmoset). No thresholds for "claim upheld" were pre-specified; results are reported over all Dice thresholds and a grid of rotation requirements | registry claims were partly assigned by us; a claim must be the authors' |
