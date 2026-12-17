---
title: "No Brains Left Behind: A Cross-Species Benchmark of Brain Extraction Methods"
author:
  - Atharva Shah^1,†^
  - Amit Subhash^1,†,\*^
abstract: |
  More than 120 brain-extraction methods have been published, many claiming to work across species. We tested those
  claims. We quoted, from each method's paper or documentation, the species it claims, and re-ran 36 methods under one
  frozen protocol on 2,015 scans from 22 datasets and eight mammalian species (37,904 standard-orientation and 114,623
  rotated runs). Of 61 explicit species claims without known train–test overlap, 32 (52%) fell below Dice 0.90 and 22
  (36%) below 0.80 once failures were counted; claims the authors had validated quantitatively failed as often as
  claims they had only stated. No method explicitly claims dog or rabbit, and 33 of 34 generic "any species" claims
  failed. Among claims that worked upright, 90° or 180° reorientations rarely mattered, but oblique head tilt broke
  several specialist rodent and pig tools. Phylogenetic distance from the training species predicted out-of-domain
  failure (ρ = 0.34, P = 0.0003). None of the 36 methods' papers tested more than one head orientation.
bibliography: references_paper.bib
csl: nature.csl
link-citations: true
geometry: margin=2.2cm
fontsize: 10pt
mainfont: "Arimo"
linestretch: 1.15
---

^1^ Luddy School of Informatics, Computing, and Engineering, Indiana University, Bloomington, IN, USA.
^†^ These authors contributed equally to this work. ^\*^ Corresponding author: Amit Subhash (atsubhas@iu.edu).

**Keywords:** brain extraction; skull stripping; MRI; benchmark; cross-species; neuroimaging; preclinical imaging;
reproducibility

# Introduction

Almost every analysis of a brain MRI scan begins by deciding which voxels belong to the brain. Registration to a
template, tissue segmentation, cortical surface reconstruction, volumetry and the preprocessing of functional and
diffusion data all start from that mask, and its errors propagate into everything built on it
[@smith2002bet; @fischl2012freesurfer; @klein2009evaluation]. Brain extraction is therefore one of the most
reused steps in neuroimaging, and one of the most crowded fields of method development: we identified 122 published
methods, from deformable surfaces and watershed transforms to atlas registration, convolutional networks and
foundation models [@smith2002bet; @segonne2004hwa; @iglesias2011robex; @isensee2019hdbet; @hoopes2022synthstrip;
@park2025pumba; @kalavathi2016review; @fatima2020review].

The field has also become cross-species. Translational neuroscience increasingly images macaques, marmosets, rodents,
pigs, dogs and rabbits, and their brains differ from the human brain in size, shape, contrast and position in the
head. Dedicated tools now exist for most of these species [@zhong2024nbest; @wang2021nhpbrainextraction;
@lin2024rs2net; @hsu2020unet; @li2025pigbet], general tools claim several species at once [@yu2022ben;
@park2025pumba; @lohmeier2019atlasbrex; @jung2021animalwarper], and some human tools are described as working on
"any brain image" [@hoopes2022synthstrip; @fani2025mindgrab].

A researcher choosing a tool for a rat or a marmoset has one thing to go on: the method paper's claim that the tool
works for that species. Those claims are almost always made on the authors' own data, in a standard head orientation,
with a single overlap metric, often with training and test data drawn from the same collection, and against ground
truth drawn under the authors' own definition of where the brain ends. Earlier comparisons of brain-extraction tools
were confined to human data and a handful of methods [@fennema2006review; @boesen2004bse; @iglesias2011robex;
@isensee2019hdbet], and rankings in medical image analysis are known to depend on these evaluation choices
[@maierhein2018challenges; @taha2015metrics]. No study has tested the claims themselves, species by species, under
conditions the authors did not choose.

Here we put those claims on trial. We installed 36 methods and ran every one of them on eight species under a single
protocol frozen before the first scored run. We tested each method on every species its authors claim, rotated each
test head through 36 orientations, fixed three hypotheses about why methods fail before seeing any outcome, measured
how mask errors propagate into a standard registration pipeline, and audited how each method had been evaluated in its
own paper. The picture that emerges is not that methods work best on the species they were trained for. It is that
many published claims of where a method works do not hold up under conditions the authors did not choose, that oblique
head tilt breaks several specialist tools that work upright, and that a method's published evaluation gives little
warning of either.

# Results

## One protocol, eight species, every claim on trial

We collected 36 methods that could be installed and run: 14 built for human MRI, 5 that claim several species and 17
built for one non-human species or a small group of them (Supplementary Table 2). Each was run under a protocol frozen
before the first scored run (Methods; deviations in Supplementary Table 4). Every method saw every scan in the same
standard orientation, on the same reference workstation, under the same memory and time limits, with per-species
settings taken from its own documentation and never tuned on test data. A crash, a timeout or an empty mask counted as
a failure with Dice 0 rather than disappearing from the average.

The test bed spans 22 public datasets (23 entries in Fig. 1a, which lists the marmoset T1- and T2-weighted scans
separately) and 2,015 scans with expert or quality-controlled ground truth from eight
species (Fig. 1a; Supplementary Table 1), whose brains differ in volume almost 3,000-fold: from 0.49 ml in mouse to
1,400 ml in human (Fig. 1b). In total we scored 37,904 runs in standard orientation and a further 114,623 runs in which
the head was rotated away from it.

To know what each method claims, we did not rely on how tools are usually described. For every method and species we
searched the method's paper and official documentation and recorded a verbatim quote: a claim is *validated* if the
paper reports a quantitative evaluation on that species, *stated* if the paper or documentation says the tool is for
that species, and a *species preset* if the tool ships a documented mode, checkpoint or template for it (Methods;
Supplementary Table 5). Statements such as "any brain image" or "any mammalian species" were recorded separately as
*generic* claims. This yielded 65 explicit claims (38 validated, 13 stated, 14 presets) and 39 generic ones (Fig. 1c).
No method explicitly claims dog or rabbit.

We also asked how the 122 brain-extraction methods we could identify had been evaluated in their papers.
We return to that audit after the benchmark, because it explains why so few of the failures below were visible in
the literature.

## Many explicit claims fail independent testing

Of the 61 explicit claims with no proven or suspected train–test overlap, 32 (52%) scored below a mean Dice of 0.90
once failures were counted, 22 (36%) below 0.80 and 49 (80%) below 0.95 (Fig. 2a,c). Claims the authors had validated
quantitatively on that species fared no better than claims they had only stated: 18 of 34 validated claims (53%) fell
below 0.90 (Fig. 2c). The pattern holds across species: 7 of 20 human claims, 13 of 16 mouse claims, 5 of 10 rat
claims and 5 of 7 marmoset claims fall below 0.90 (Fig. 2b, which also counts the four circularity-guarded claims).
Human claims were scored on 384 adult T1-weighted scans, the contrast every human tool claims; mouse, rat, pig and
macaque claims on the gold-standard collections listed in Supplementary Table 6, which also gives every claim's score
per dataset.

The failures are not confined to obscure tools or to unvalidated claims. BEN, a widely used multi-species network
[@yu2022ben], reports results on human data and reaches a Dice of 0.44 on our adult T1-weighted human scans, while
delivering 0.95 on macaque. The NHP U-Net of Wang et al. [@wang2021nhpbrainextraction], which reports Dice ≥ 0.93 on
two transfer-learned pigs, fails on 66% of our 32 piglets (mean Dice 0.08). MU-Net and atlasBREX, both validated on
mouse or macaque in their papers, reach 0.55 on mouse and 0.58 on macaque. AFNI's \@animal_warper
[@jung2021animalwarper] is the best tool we tested on rat (0.964) and fails outright on 40% of macaque scans, and
3dSkullStrip's rat mode fails on 47% of rat scans. FastSurfer [@henschel2020fastsurfer] produces excellent human masks
when it runs (median Dice 0.96) but does not complete on 14% of the adult T1-weighted scans.

Some claims hold. NBEST [@zhong2024nbest] delivers 0.971 on macaque and 0.968 on marmoset; HD-BET
[@isensee2019hdbet] 0.968 on human; \@animal_warper 0.964 on rat; PigBET [@li2025pigbet] 0.929 on pig; RS2-Net
[@lin2024rs2net] 0.949 on the mouse dataset not known to overlap its training data (Fig. 2a). The tools that keep
their promises tend to be specialists tested on data that resembles what they were built on. Generic claims are a
different matter: of 34 species covered only by statements such as SynthStrip's "any brain image" or PUMBA's "any
modality, mammalian species and pathology", 33 fell below 0.90 (Fig. 2c), with PUMBA reaching 0.15 on pig and 0.43 on
dog and SynthStrip failing to produce a usable mask on half or more of the pig, rat and dog scans.

Five objections deserve an answer. The first is that our cut-off is arbitrary. The share of failing claims rises
smoothly with the threshold (Fig. 2c): 20% at Dice 0.70, 36% at 0.80, 52% at 0.90 and 80% at 0.95, so no single
cut-off drives the result. The second is that some claims are weak or duplicated: two pairs of claims share one model
(BET and BET2; the two ANTsX mouse entry points) and three rest on thin evidence (a parameter hint in
\@animal_warper's help, for mouse and for rat; human data used as a pretraining base for the NHP U-Net). Removing all
five leaves 29 of 56 claims (52%) below 0.90. The third is train–test overlap we could not see. Only 14 of the 61
unguarded claims rest entirely on subjects
audited as independent of the method's training data; for the other 47, including NBEST, training lists are not
public (Supplementary Table 3). Undetected overlap can only inflate a score, so it could explain why a claim passes,
not why it fails: among the 14 fully audited claims, 9 fall below 0.90. The fourth is that our ground truth might draw
the brain boundary in a different place from the method's authors. For marmoset, the one claimed species whose primary
test set has alternative boundary definitions, rescoring against them moved each method's mean Dice by at most 0.03;
these alternatives share the same atlas origin, so they test the convention, not the atlas. The fifth is that Dice is
the wrong yardstick. Ranking methods by boundary distance instead of overlap reorders them only partly: Kendall's τ
between the Dice and boundary rankings has a median of 0.82 across test sets, falling to 0.40 in the worst case.

## Oblique tilt, not reorientation, breaks some tools that work upright

Standard orientation is a convenience of benchmarks, not of scanners. Animals are scanned prone, supine or in
stereotaxic frames, heads are tilted in the coil, and the orientation written into animal image headers is often
wrong by 90° or 180°. We presented each test head in 24 lossless reorientations (every 90° and 180° rotation of the
image axes, which changes no voxel value) and in 12 oblique rotations between 15° and 180° (which require
interpolation), and measured how often a method still produced a usable mask (Dice ≥ 0.8). Oblique rotation of a
thin-slab image pushes brain out of the field of view, so before scoring we rotated every ground-truth mask and back:
orientations in which this round trip itself lost more than 10% of the brain, as for three of the five rat test scans
and many non-T1 human scans, were set aside (Fig. 3a). Because a tool that fails upright also fails rotated, we judge
robustness on the 34 rotation-tested claims that work upright (mean Dice ≥ 0.80).

Lossless reorientation was rarely the problem. All but one of the 34 kept producing usable masks in at least 90% of the
90° and 180° reorientations of scans they handled upright (Fig. 3b). The exception is RS2-Net, the most accurate mouse
tool in standard orientation (Dice 0.949), which produced a usable mask in only 15% of them. Oblique tilt mattered
more. Of the 32 upright-working claims with a valid oblique test, 15 fell below a usable mask in 90% of valid oblique
rotations and four below half: RS2-Net (10%), AIDAmri on mouse (4%), PigBET, the one tool that delivers on pig (27%),
and the Mouse Brain Extractor (38%; 68% if only orientations whose round trip keeps Dice ≥ 0.95 are counted). Oblique
results for rat rest on the two isotropic rat test scans.

Rotation therefore narrows the set of dependable claims further, but less than upright failure does (Fig. 3c). Of the 52
claims with valid rotation tests, 25 reach Dice 0.90 upright and 14 of those also produce usable masks in at least 90%
of reorientations and of valid oblique rotations; under the most lenient combination we examined (Dice ≥ 0.80 and
half of each), 28 of 52 hold. Only one of 16 mouse claims and none of three pig claims meet the strict combination.

## Failure is hard to predict from a method's design

If failure followed from how a method is built, users could avoid it by reading the methods section. We tested that
idea directly. Before any outcome existed we coded each method's built-in assumptions from its paper and fixed three
hypotheses with their tests, using the species each method was declared for before the runs (Methods). Two effects
were not detected (Fig. 4a). Methods that build in a strong prior on head pose (templates, atlases, mandatory
reorientation) did not lose detectably more accuracy under rotation than methods without one (Cliff's δ = 0.11, 95% CI
−0.29 to 0.51; P = 0.62). Methods that assume a particular intensity profile did not show detectably more boundary
catastrophes (δ = −0.38, 95% CI −0.95 to 0.50; P = 0.89). With 32 and 24 methods these tests could miss moderate
effects, as the intervals show; what they rule out is a strong, readable link between declared design and failure.
The pose test used all 36 orientations, including oblique ones we later found invalid for thin-slab scans; restricted
to the lossless reorientations, or to lossless plus valid oblique rotations, it remains null (δ = 0.12 and −0.11;
exploratory).

The third hypothesis was supported. The further a target species sits from the nearest species a method was built
for, measured as evolutionary divergence time, the more accuracy the method loses there (Spearman ρ = 0.34, 95% CI 0.21
to 0.44, n = 207 method–species pairs; within-method permutation test, P = 0.0003; Fig. 4b). The relation
is real but loose: at the same divergence, some tools lose nothing and others lose everything. Grouped by family, no
class of method transfers reliably (Fig. 4c). Classical, deep-learning, foundation-model and template tools all fall to
a median Dice of 0.1 or lower on at least one species they were not built for.

The practical reading is uncomfortable. Neither a method's architecture nor its declared assumptions reliably tell a
user whether it will work on their data. Distance from the training species raises the risk, but only testing settles
it.

## Published evaluations could not have revealed this

If so many claims fail, why does the literature not say so? We read the evaluation section of each benchmarked
method's own paper and recorded, with a verbatim quote, how the tool had been tested (Fig. 5a; Supplementary Table 7).
None of the 36 papers or documentation pages tested the tool on images presented in more than one head orientation;
22 evaluated only standard-orientation data (several after explicitly reorienting test images to a template) and 14
did not say. Fourteen stated that their test subjects were independent of their training data and 11 needed no
training data; one evaluated on its training data, one used same-cohort cross-validation and nine did not say.
Eighteen scored masks against manual references, 8 reported no mask-accuracy metric at all (2 more could not be
checked because the full text was inaccessible), and only 12 reported a boundary metric alongside overlap.

Train–test overlap is not a technicality. BEN ships two rat checkpoints, one trained on the very dataset we use for
rat testing and one trained elsewhere. On the same seven rats, with everything else fixed, the first scores 0.921 and
the second 0.708 (Fig. 5b). The 0.213 gap is the inflation a reader would inherit from a paper that tested on its
own training data, and its direction holds in every subject. Some of the gap may reflect the second checkpoint's
different scanner, so we treat it as an upper bound on leakage rather than a pure estimate.

The definition of "brain" itself varies between datasets enough to move scores. Two ground-truth masks of the same
human head can differ in volume by 28% (MRBrainS18: brain only versus intracranial volume) or 18% (Mindboggle: tight
versus re-derived); a dog label union and its closed envelope differ by 18%, and marmoset masks with and without the
extra-cerebral CSF shell by 8% (Fig. 5c). A method that happens to share its authors' convention gains points that a
different convention would take away; we therefore never pool conventions and report each separately.

Finally, many published tools cannot be tested at all: of 122 methods, 40 release no code, 6 have
environments that no longer build, 3 release no weights and 3 link to dead repositories.

## Small mask errors become large downstream errors

A Dice of 0.95 sounds close enough to 1. We asked whether the remaining errors matter by passing each method's masks
through a standard registration pipeline (skull-strip, register to a template, transfer 62 manually labelled cortical
regions back [@klein2012mindboggle; @avants2008syn]) on the 100 subjects of Mindboggle-101, and comparing label
accuracy with that obtained from the expert mask.

They matter. Sixteen of the 19 human-claiming tools evaluated on all 100 subjects produce significantly worse label
transfer than the expert mask (paired Wilcoxon tests; Fig. 6a). For most the loss is a few hundredths of
Dice per label (HD-BET loses 0.012, SynthStrip 0.007), which across 62 regions and every subject of a study is not
negligible, although part of the smallest losses may reflect Mindboggle's re-derived reference masks, which are 18%
larger than its tight ones and so favour generous masks. BEN loses 0.31. Only three tools are indistinguishable from
the expert mask: FastSurfer, ANTsPyNet's human model and ANTs (whose template subjects overlap Mindboggle). Tools built
for other species fare far worse on human brains: PigBET masks cut label-transfer accuracy by 0.62, the mouse-trained
ANTsX model by 0.57.

The size of the downstream loss is predictable from the mask. Across 1,804 method–subject pairs, mask Dice tracks the
downstream loss closely (Spearman ρ = 0.69; Fig. 6b), and boundary error and brain-volume error do almost as well
(ρ = −0.55 and −0.53). The extraction scores in Fig. 2 are therefore not abstract: a tool that misses its claimed
species by a few points of Dice carries that error into every analysis built on its masks.

# Discussion

Brain extraction is usually treated as solved: a preprocessing step with mature, well-validated tools. Our results
say that this is true for adult human T1-weighted scans in standard orientation and for a few specialist tools on
data resembling their training data, and not much further. Many of the species claims we tested did not hold,
oblique head tilt broke several specialist tools that work upright, and the published record gave little warning of
either.

The gap between claim and delivery is not mysterious once one looks at how claims are made. A method paper tests its
tool on data the authors chose, in the orientation the tool expects, with ground truth drawn under the authors' own
conventions and, in one of the 36 papers we audited, on test data that overlapped the training data (one more used
same-cohort cross-validation and nine do not say). Each of these choices is reasonable in isolation. Together they
produce estimates of performance that describe the authors' setting rather than the user's. Our design removed those
choices one at a time (a common protocol, independent data, intention-to-treat scoring, rotation, a circularity
audit), and many claims did not survive.
Validation in the original paper was no protection: validated claims failed as often as stated ones. That we could
not detect a link between declared design priors and failure points the same way: careful reading of a methods
section is not enough, and the only reliable guide to whether a tool works on a new species or setting is a test on
that species or setting.

These findings have practical consequences. A user who skull-strips a rodent dataset with a tool that claims rats
should not assume the masks are right, should avoid oblique positioning or test it, and should inspect every mask.
Supplementary Table 3 gives, for every claimed method–species pair, the measured accuracy, failure rate and
rotational robustness on subjects without known train–test overlap, which can serve as a first guide. For method
developers, our results
suggest a minimum standard of evidence for a species claim: intention-to-treat failure rates rather than accuracy on
successes, boundary metrics alongside Dice, a rotation test, an explicit list of training subjects, and a statement
of the ground-truth convention. Each of these is cheap; the harness we release runs all of them for a new method
through a single wrapper script.

Our study has limitations. We drew no new manual masks. Marmoset ground truth is a quality-controlled pseudo-ground
truth refined from atlas-propagated labels and accepted by a single rater, so we classed it as silver and guarded the
registration-based tools that share its construction. Dog and rabbit rest on 39 and 12 gold-standard scans (40 dog
scans in total), and some dog scans are repeat sessions of the same animals; no method claims either species
explicitly. Most animal species are represented by one or two datasets (macaques from a developmental cohort, pigs as
piglets, rabbits as neonatal ex vivo brains), so a failed claim means failure on that data, not on every scan of the
species; Supplementary Table 6 gives each claim per dataset. For 47 of the 61 unguarded explicit claims the training
data are not public; we argued above that this can only favour the methods, but it leaves their successes, not their
failures, open to question. Out-of-domain combinations were run on ten subjects per dataset and the rotation battery
on five (three for the slowest methods); marmoset ground truth was finalised after the battery ran, so marmoset claims
have no rotation results, and oblique rotations could be tested on only two of the five rat test scans (none for the
three slowest rat tools). The interpolation ceiling screens out lost brain, not blurring of intensities, so oblique
results on anisotropic scans remain an upper bound on difficulty. Thresholds for calling a
claim upheld were chosen after the protocol was frozen, which is why we show results across the whole range. Every
audit entry carries a verbatim quote and its source (Supplementary Tables 5 and 7) so that each can be checked. Full
texts of three papers (nBEST, PigBET, RS2-Net) were not accessible, so their
entries rest on abstracts and documentation. Finally, all accuracy figures come from one reference workstation with a
120 GB memory cap; a few
methods may succeed on larger machines.

Brain extraction across species will not be settled by another method paper. It needs a shared, living test bed in
which claims are made on data the authors did not choose. We release the protocol, the harness, every predicted mask
and every per-scan score so that new methods, species and datasets can be added under the same rules.

# Methods

## Protocol and deviations

The evaluation protocol (version 1.0) was frozen on 2026-12-10, before any scored run, and fixed the units of
analysis, ground-truth tiers, standard orientation, rotation battery, method configuration, outcome definitions,
statistics, circularity audit and downstream analysis. Every later change was logged with its date and reason in a
deviations table (Supplementary Table 4). The principal deviations were a reduced rotation battery and out-of-domain
subset (costed as infeasible at full size), a futility rule for repeated timeouts, a per-run memory cap, deterministic
settings for ANTs, and the re-running of outcomes caused by computing infrastructure rather than by the methods.

## Datasets and ground truth

We used 22 public datasets (Supplementary Table 1). Human data comprised NFBS [@puccio2016nfbs], LPBA40
[@shattuck2008lpba40], CC-359 [@souza2018cc359], Mindboggle-101 [@klein2012mindboggle], MRBrainS18, IBSR, the
Hammersmith atlas subjects [@hammers2003atlas], the SynthStrip evaluation set [@hoopes2022synthstrip] (T1-, T2-, PD-
and FLAIR-weighted, quantitative T1, MR angiography, diffusion and echo-planar images), neonatal scans from the
developing Human Connectome Project [@makropoulos2018dhcp] and brain-tumour scans from TCGA. Macaque data comprised the
UNC-Wisconsin Rhesus Neurodevelopment database, PRIME-DE [@milham2018primede] with the masks released by Wang et
al. [@wang2021nhpbrainextraction], and BORDEAUX24. Marmoset data came from Brain/MINDS NA216 [@hata2023na216]; rat
and mouse data from CAMRI [@hsu2021isotropic; @hsu2020unet] and the in vivo NeAt C57BL/6J atlas [@ma2008invivo]; pig data from the Illinois
piglet collection [@larsen2023pigletdata; @stanke2023maskrcnn]; rabbit data from the SPOT-A neonatal atlas
[@ferraris2018rabbit]; and dog data from two Vienna awake-dog collections and the Czeibert label map
[@czeibert2019caninelabel].

Ground truth was classed as gold (manual, or automatic and fully corrected by an expert), silver (tool-derived with
documented quality control) or survey (atlas- or registration-propagated). Survey data were not scored. Each dataset
records its ground-truth convention (treatment of cerebrospinal fluid, dura, brainstem cut level, olfactory bulbs);
datasets with different conventions were never pooled. Claims were tested on a fixed primary test set per species,
the highest available tier with a brain-only convention: for human, the adult T1-weighted scans of NFBS, LPBA40, IBSR
and the SynthStrip set (384 scans; every human tool claims T1-weighted input, not all claim other contrasts); for
macaque, UNC-Wisconsin; for marmoset, the NA216 pseudo-ground truth (T1- and T2-weighted); for mouse, CAMRI and NeAt;
for rat, CAMRI; for pig, the Illinois piglets; for rabbit, SPOT-A; for dog, the two Vienna collections.

Marmoset ground truth was built for this study because no manual marmoset masks are public. Starting from the
NA216 atlas-propagated six-class labels, we removed the extra-cerebral CSF shell while keeping the ventricles, filled
holes, kept the largest component and refined the boundary within ±2 voxels by a per-subject Gaussian mixture on T2-
and T1-weighted intensities (parameters frozen before any method output existed). Twenty subjects stratified by age,
sex and acquisition batch were rated by one rater in a blinded click-through interface showing one candidate outline
per card; 19 were accepted and became silver ground truth for both T1- and T2-weighted scans. Five blind repeats
agreed in 4 cases. Because the ground truth derives from atlas registration, registration-based extractors were
marked as suspected circular on marmoset.

## Methods and configuration

We included every method from the catalogue for which code and weights could be obtained and installed (Supplementary
Table 2). Each was wrapped in a script with a common interface (input image, output binary mask in the input grid).
Species presets were taken from each method's documentation and declared before any run; for species without a
documented preset we used the closest-size documented preset, a rule declared in advance. No parameter was tuned on
test data. Before any run, each method's registry entry declared the species it was built for; this declaration
set the in-domain and out-of-domain subsets and was used by the pre-specified hypothesis tests. A combination was
skipped only when a run was physically impossible (for example, no whole-head pig template exists for ANTs or
atlasBREX). Every run recorded software version, environment lock file or container digest, weight checksums, runtime
and device.

## Species claims audit

Because the registry declaration was partly ours (for example, registration-based tools were assigned every species
with a published template), the claim analysis uses a separate, source-quoted audit. For each of the 36 methods and 8
species we searched the method's paper (full text where accessible) and official documentation and recorded the
strongest applicable level with a verbatim quote and a locatable source: *validated* (a quantitative evaluation on that
species is reported), *stated* (the paper or documentation says the tool is for that species), *species preset* (a
documented species-specific mode, checkpoint, flag or template ships with the tool), *generic* (only a statement such
as "any species" or "any brain image" covers it) or none (Supplementary Table 5). Every quote was copied from the
source; full texts for nBEST, PigBET and RS2-Net were not accessible,
so their entries rest on abstracts and documentation. The audit removed 11 registry pairs (ANTs' six non-human
species, PUMBA's pig, rabbit and dog, SAMson's rat and \@animal_warper's marmoset became generic) and added 5
(\@animal_warper mouse, the skull-stripper tool on rat, the CAMRI U-Net on mouse, and the NHP U-Net on human and
marmoset). Added pairs had been run as out-of-domain combinations, on ten subjects per dataset.

## Harness, orientation and computing

Each image was reoriented to the closest RAS axis frame by exact axis permutation and flips, without resampling, and
masks were mapped back to the input grid before scoring. In-domain combinations were run on all subjects;
out-of-domain combinations on ten subjects per dataset chosen by fixed seed. Runs were performed on a reference
workstation (24 CPU cores, one NVIDIA RTX A6000 GPU, 125 GB RAM) and, for throughput, on two university clusters.
GPU methods were released to cluster GPUs only after an equivalence test (identical outcome and |ΔDice| ≤ 10⁻³ on at
least three cells per method). A run was capped at the method's declared time limit (10 min to 3 h) and at 120 GB of
memory, measured as the proportional set size of its whole process tree. After three consecutive timeouts of one
method on one dataset, its remaining runs there were recorded as systematic timeouts. Runs whose outcome was caused by
the computing infrastructure (out-of-memory kills from co-scheduled jobs, filesystem stalls, lost writes) were
discarded and re-run; all such events are logged in Supplementary Table 4. ANTs was run with fixed initialisation and
one thread, because its default random initialisation and multi-threaded reductions changed results between
repeats.

## Rotation battery

For five subjects per dataset (three for methods with median runtime above 5 min), chosen by fixed seed before any
run, each image was presented in 36 orientations: the 24 proper rotations of the cube (axis permutations with
determinant +1, including the identity; lossless) and 12 rotations sampled from SO(3) with a fixed seed, applied in
voxel space with linear interpolation. Each predicted mask was mapped back to the original grid (nearest neighbour)
and scored against the original ground truth; a rotation was counted as a success if Dice ≥ 0.8. Reflections were
excluded. Because oblique rotation of an anisotropic or thin-slab grid moves brain out of the field of view, we
measured an interpolation ceiling for every subject and oblique angle by rotating the ground-truth mask and back with
the same code (harness `resample_control_dice`); oblique orientations whose ceiling fell below Dice 0.9 were excluded
from oblique success rates (Fig. 3a); 32,780 of the 38,208 oblique runs (86%) fell in valid orientations, alongside
76,415 lossless reorientation runs. Marmoset subjects were not in the battery, which was fixed before the marmoset
ground truth existed. Lossless robustness of a claim was computed on the subjects whose upright mask was usable
(Dice ≥ 0.8), so that upright failure is not counted twice; Supplementary Table 3 gives both this and the
unconditional value.

## Outcomes and statistics

Each run was classified as ok, failed (crash, timeout, or empty mask smaller than 1% of the ground-truth volume),
skipped by design, or missing because of infrastructure. Accuracy metrics were Dice, Jaccard, 95th-percentile
Hausdorff distance (HD95) and average symmetric surface distance in millimetres and in ground-truth voxels, normalised
surface Dice [@nikolov2021nsd] at tolerances of one and two voxels, sensitivity, specificity and volume error.
Cross-species boundary comparisons used HD95 divided by the cube root of ground-truth volume (nHD95). Primary
summaries used intention-to-treat scoring, with failures scored as Dice 0 and HD95 equal to the image diagonal.

A claim's verdict used the mean intention-to-treat Dice over the subjects of its species' primary test set that were
not circularity-guarded; claims whose every subject was guarded were reported separately. Rotational robustness was
summarised per claim as the mean share of the 24 lossless reorientations and of the valid oblique rotations with a
usable mask. Thresholds for upholding a claim were not pre-specified, so we report the share of failing claims at every
Dice threshold from 0.50 to 0.99 and, for rotation, over a grid of upright-Dice (0.80–0.95) and orientation-success
(50–90%) requirements; a sensitivity set ("core") drops two claims that duplicate another claim's model and three that
rest on weak evidence. This analysis is exploratory. Within datasets, methods were compared
by Friedman tests followed by paired Wilcoxon tests, with Cliff's δ as effect size; rank
stability was assessed by 2,000 subject bootstraps and Kendall's τ between rankings under different metrics.
Multiple comparisons were controlled with the Holm procedure [@holm1979] within each family of tests (the three
pre-specified hypotheses; pairwise method comparisons within a dataset; the downstream comparisons across methods);
all P values reported in this paper are Holm-adjusted.
Confidence intervals are 2,000-resample bootstrap intervals (seed 12345).

## Pre-specified hypotheses

Three hypotheses and their tests were written and time-stamped before any outcome they use existed, together with a
frozen coding of each method's priors from its paper. (a) Methods with a hard pose prior lose more Dice under
rotation: one-sided Mann–Whitney test of the per-method median drop (standard minus worst orientation, failures as 0)
between methods with a hard pose prior (n = 19) and those without (n = 13). (b) Out-of-domain loss grows with
phylogenetic distance: one-sided Spearman correlation between the divergence time [@kumar2022timetree] from the target
species to the nearest claimed species and the drop in median intention-to-treat Dice from claimed to target species,
over method–target pairs, with a within-method permutation test (10,000 permutations). (c) Methods with an intensity
prior have more boundary catastrophes (nHD95 > 0.10): one-sided Mann–Whitney test, intensity prior (n = 20) versus
none (n = 4). The three primary tests formed one family at α = 0.05. Circularity-guarded and survey
cells were excluded.

## Circularity audit

For each method and dataset we recorded, from primary sources, whether the test subjects had been used to train or
validate the method (proven, suspected, none or unknown), with a citation for each entry; ground truth derived from a
benchmarked tool counts as proven for that tool. Proven and suspected combinations were excluded from headline
results and reported separately. The audit has 113 entries (24 proven, 22 suspected, 48 none, 19 unknown). The
circularity premium was measured by running BEN's two rat checkpoints (one trained on the CAMRI rat data used here,
one on other rat data) on the same seven CAMRI rats with all other settings fixed.

## Downstream analysis

For each Mindboggle-101 subject and each mask source (expert mask or method mask), the masked T1-weighted image was
registered to the MNI152NLin2009cAsym template [@fonov2011mni152] with ANTs SyN [@avants2008syn] (rigid, affine and
SyN stages with fixed parameters, regular sampling and a fixed seed). Labels were transferred by leave-one-out: each
subject's manual DKT labels [@klein2012mindboggle] were pushed to template space through its expert-mask
registration, the other subjects' labels were combined by majority vote, and the resulting atlas was pulled back to the
target through the registration under test. The outcome was the change in mean label Dice relative to the
expert-mask registration, compared by paired Wilcoxon tests across methods, and related to mask
accuracy by Spearman correlation. Human-claiming methods were evaluated on all 100 subjects and other methods on ten.

## Evaluation-practice and literature audits

For each of the 36 benchmarked methods we read its primary paper (full text where accessible, otherwise abstract and
official documentation) and recorded, each with a verbatim quote and source: whether the tool was tested on images in
more than one head orientation (training augmentation did not count), whether test subjects were independent of
training data, what reference masks were used and which mask-accuracy metrics were reported (Supplementary Table 7).

To place the 36 methods in the wider literature we searched PubMed (574 records), Europe PMC (644), bioRxiv and medRxiv
preprints via Europe PMC (65), arXiv (103) and OpenAlex (2,146) on 2026-12-10 and chased citations backward (252) and
forward (165) from five seed papers; 3,949 records reduced to 2,413 after de-duplication, from which 122 distinct
brain-extraction methods were identified; Scopus, Web of Science and IEEE Xplore were not searched. This catalogue is
used only for the counts of code and weight availability.

## Ethics

This study analysed only publicly available, de-identified MRI datasets that were acquired under the approvals of
their original studies (Supplementary Table 1). No new human or animal data were collected, so no additional ethics
approval was required.

## Use of AI tools

AI tools assisted with coding and with literature screening and data extraction. The authors checked all outputs and
take full responsibility for the content.

## Data and code availability

All datasets are public and are cited in Methods; Supplementary Table 1 lists the scans used. Oxford PRIME-DE data were
acquired with support from the MRC UK, BBSRC UK and the Wellcome Trust. The protocol, harness, method wrappers and
analysis code are available at https://github.com/Atharva-Shah-2298/no-brains-left-behind under the MIT licence.
Per-run scores for every dataset, the marmoset pseudo-ground truth and the predicted standard-orientation masks are
on Zenodo under the licence of each source: doi:10.5281/zenodo.25393410 (CC BY 4.0 sources, scores and pseudo-ground
truth), doi:10.5281/zenodo.25394248 (IXI-derived scans, CC BY-SA 4.0) and doi:10.5281/zenodo.25394592 (PRIME-DE and
Illinois piglets, CC BY-NC-SA 4.0). Masks are not redistributed for CC359, LPBA40, Hammersmith n30r95, MRBrainS18,
TCGA, dHCP, IBSR, the canine label map, the NeAt mouse atlas and the UNC-Wisconsin macaques, whose terms do not allow
it or do not state it.

# Acknowledgements

We thank the authors of every method and dataset evaluated here for releasing their work.

# Author contributions

Atharva Shah and Amit Subhash contributed equally to this work, and both authors approved the final manuscript.

# Conflicts of Interest

The authors declare no conflicts of interest.


![**A harmonized benchmark of 36 methods in eight mammals.** **a**, Scored scans per species by ground-truth tier
(gold: manual or expert-corrected; silver: tool-derived with quality control); labels give the number of datasets
(marmoset T1- and T2-weighted scans counted separately). **b**, Brain volume of the ground truth per species (dot:
median of one dataset, several dots per species when it has several datasets; line: range), log scale. **c**, The 36
methods (columns, coloured by role) by species (rows): dark,
species claimed explicitly by the method's authors (quoted source, Supplementary Table 5) and tested; medium, covered
only by a generic claim ("any species"); light, not claimed, tested; grey, skipped because the run is
impossible.](figures/fig1.png){width=100%}

![**Many explicit claims fail independent testing.** **a**, Every explicit species claim (validated in the method's
paper: circles; stated, or species preset shipped, without validation: squares), scored on that species' primary
test set in standard orientation: mean Dice with failures counted as 0 (left) and failure rate (right).
Dashed and dotted lines mark 0.90 and 0.95; the shaded area is below 0.90. Hollow markers: circularity-guarded claims
(trained on the test data, or ground truth built by the same kind of method). **b**, Claims per species by Dice band,
including guarded claims; labels give claims below 0.90 out of all claims. No method claims dog or rabbit explicitly.
**c**, Share of unguarded claims that fail at every Dice threshold: all explicit claims, claims validated in the
method's paper, and generic ("any species") claims.](figures/fig2.png){width=100%}

![**Oblique tilt, not reorientation, breaks some tools that work upright.** **a**, Validity of the oblique rotations:
Dice of each ground-truth mask rotated by each of the 12 oblique angles and back, the best score any method could
reach (one dot per subject and angle, rotation-battery subjects of each primary dataset). Orientations below 0.9
(dashed line), as in thin-slab rat scans, were excluded from oblique success rates. **b**, The 34 rotation-tested
claims that work upright (mean Dice ≥ 0.80): share of the 24 lossless 90°/180° reorientations yielding a usable mask
(Dice ≥ 0.8) on scans the tool handles upright (x), and share of valid oblique rotations yielding one (y). Claims with
no valid oblique orientation (thin-slab rat scans only) are shown below the axis; labelled claims fall below 0.9 on x
or 0.5 on y. **c**, Of the 52 claims with valid rotation tests, the number that hold when a given Dice is required
upright (columns; in brackets, the number meeting the upright requirement alone) and a given share of both
reorientations and valid oblique rotations must yield a usable mask (rows).](figures/fig3.png){width=100%}

![**Failure is hard to predict from a method's design.** **a**, The three hypotheses fixed before any outcome existed:
effect sizes with bootstrap 95% CIs and P values. **b**, Dice drop from a method's declared species to an
undeclared target species against the divergence time between the target and the nearest declared species (one point
per method–target pair, coloured by target). **c**, Median Dice out of domain (failures as 0) by method family and
target species; in parentheses, species declared for the family's methods in the pre-run registry (which assigned
template tools every species with a template, so these are not the authors' claims).](figures/fig4.png){width=100%}

![**Published evaluations could not have revealed this.** **a**, How the 36 benchmarked methods were evaluated in their
own papers or documentation (each entry with a verbatim quote, Supplementary Table 7): whether test images were
presented in more than one head orientation, whether test subjects were independent of the training data, what
reference masks were used, and which mask-accuracy metrics were reported. **b**, The same BEN architecture on the same
seven CAMRI rats with a checkpoint trained on CAMRI and one trained elsewhere. **c**, Volume ratio between two
ground-truth definitions of the same brains (red line: median).](figures/fig5.png){width=100%}

![**Small mask errors become large downstream errors.** **a**, Change in mean label-transfer Dice (62 Mindboggle DKT
regions, leave-one-out atlas) when the expert mask is replaced by each method's mask; mean and bootstrap 95% CI.
Filled: tools declared for human before the runs (n = 100 subjects); open: other tools, including the NHP U-Net, whose
human claim surfaced only in the post-hoc claims audit (n ≈ 10). Asterisks: paired
Wilcoxon P < 0.05; †: circularity-guarded on Mindboggle. **b**, Mask Dice against the change in label-transfer Dice
for every unguarded method–subject pair (Spearman ρ = 0.69, n = 1,804).](figures/fig6.png){width=100%}

# References
