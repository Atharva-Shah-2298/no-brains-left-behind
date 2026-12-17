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

| Species | Dataset | Modality | GT tier | GT convention | Scored scans |
|---|---|---|---|---|---|
| dog | czeibert2019_labelmap | T1w | silver | label_union_envelope | 1 |
| dog | vienna_aon2024 | T1w | gold | brain | 28 |
| dog | vienna_boch2023 | T1w | gold | brain | 11 |
| human | CC359 | T1w | silver | brain | 359 |
| human | Hammersmith_n30r95 | T1w | silver | brain | 30 |
| human | IBSR_v2 | T1w | gold | brain | 18 |
| human | LPBA40 | T1w | gold | brain | 40 |
| human | MRBrainS18 | T1w | gold | icv_union_of_labels | 7 |
| human | Mindboggle101 | T1w | silver | brain_rederived_dilated | 100 |
| human | NFBS | T1w | gold | brain | 125 |
| human | SynthStrip | DWI | gold | brain | 32 |
| human | SynthStrip | EPI | gold | brain | 43 |
| human | SynthStrip | FLAIR | gold | brain | 17 |
| human | SynthStrip | MRA | gold | brain | 50 |
| human | SynthStrip | PDw | gold | brain | 82 |
| human | SynthStrip | T1w | gold | brain | 201 |
| human | SynthStrip | T2w | gold | brain | 125 |
| human | SynthStrip | qT1 | gold | brain | 32 |
| human | TCGA | T1w | silver | brain | 132 |
| human | dHCP_neonatal | T2w | silver | brain | 40 |
| macaque | bordeaux24 | T1w | silver | brain | 9 |
| macaque | primede | T1w | silver | brain | 133 |
| macaque | uncw | T1w | gold | brain | 161 |
| marmoset | na216 | T1w | silver | marmoset_pseudogt | 19 |
| marmoset | na216_T2w | T2w | silver | marmoset_pseudogt | 19 |
| mouse | camri_ds002868 | T2w_RARE | gold | brain | 16 |
| mouse | neat_c57bl | T2star_invivo_MRM | gold | brain | 10 |
| pig | larsen_idb5784165 | T1w | gold | brain | 32 |
| rabbit | spota_neonatal | T1w_exvivo | gold | label_union_fissure_open | 12 |
| rat | camri_ds002870 | T2w_RARE | gold | brain | 131 |

# Supplementary Table 2. Methods

Role, family, species claimed by the authors, version and skipped species. Per-species presets are declared in
`benchmark/harness/registry_grg1.py`.

| Method | Role | Family | Explicit claims (audit) | Declared before runs (registry) | Per-species configuration | Version | Skipped |
|---|---|---|---|---|---|---|---|
| antspynet_human | human tool | deep learning | human (stated) | human | marmoset: t2; rat: t2; mouse: t2; *: t1 | antspynet 0.3.2, antspyx 0.6.3, tensorflow 2.22.0 |  |
| bet2 | human tool | classical | human (stated) | human |  | FSL bet2 (bex-fsl) |  |
| brainmage | human tool | deep learning | human (validated) | human | *: input reoriented (header, exact) to LPS = SRI-24 training voxel order; no atlas registration | CBICA/BrainMaGe 2c8395b resunet_ma |  |
| deepbet | human tool | deep learning | human (validated) | human |  | deepbet 1.0.2 |  |
| deepbrain | human tool | deep learning | human (validated) | human |  | iitzco/deepbrain dbeff0e Extractor, threshold 0.5 |  |
| deepmri | human tool | deep learning | human (validated) | human |  | GUR9000/Deep_MRI_brain_extraction 714dac1 deep3Dpredict defaults |  |
| evac | human tool | deep learning | human (validated) | human |  | dipy 1.12.1 EVACPlus |  |
| fastsurfer | human tool | deep learning | human (stated) | human | *: run_prediction defaults (--vox_size min, --image_size auto); empty-label assertion -> empty mask | FastSurfer v2.6.1 (6fa0b02) FastSurferCNN/VINN seg -> mri/mask.mgz |  |
| fs_watershed | human tool | hybrid | human (validated) | human |  | mri_watershed (FS 8.1.0) |  |
| fsl_bet | human tool | classical | human (validated) | human | *: bet -f 0.5 (no animal mode) | FSL bet (bex-fsl) |  |
| hdbet | human tool | deep learning | human (validated) | human | *: GPU with TTA, CPU --disable_tta (human wrapper convention) | HD_BET 2.0.1 |  |
| mindgrab | human tool | synthetic-trained | human (validated) | human | *: non-human & maxFOV<150mm: header-only zoom x(180/maxFOV), mask re-stamped 1:1; --no-optimize (no mask effect), --border 0 | brainchop 0.2.5, tinygrad 0.13.0 |  |
| robex | human tool | hybrid | human (validated) | human | *: non-human: run native; on failure retry once with non-human & maxFOV<150mm: header-only zoom x(180/maxFOV), mask re-stamped 1:1 | ROBEX 1.2 |  |
| synthstrip | human tool | synthetic-trained | human (validated) | human | *: non-human & maxFOV<150mm: header-only zoom x(180/maxFOV), mask re-stamped 1:1 | nipreps.synthstrip + FreeSurfer synthstrip.1.pt |  |
| afni_3dskullstrip | multi-species | classical | human (stated), macaque (preset), marmoset (preset), rat (preset) | human, macaque, marmoset, rat | human: default; rat: -rat; macaque: -monkey; marmoset: -marmoset; mouse: -rat (closest-size rule); rabbit: -marmoset (closest-size rule); pig: -monkey (closest-size rule); dog: -monkey (closest-size rule) | AFNI 26.3.16 linux_rocky_8 + afni_libs (libGLw/libXm debs) |  |
| ants | multi-species | template/atlas | human (stated) | human, macaque, marmoset, rat, mouse, rabbit, dog | human: MICCAI2012 OASIS T_template0 + prob/reg masks (frozen path); macaque: NMT v2.0 sym head/brainmask, -c 3x1x2x3 (T1); dog: Datta 2012 in-vivo head T1, -c 3x1x2x3; rabbit: RBT v1.0 T1 head, -c 3x1x2x3; marmoset: MBM v3 largeFOV head, -c 3x3x2x1 (T2); rat: SIGMA v2.0 in-vivo head (0..1000), -c 3x3x2x1; mouse: ANTsXNet B-spline T2w head, -c 3x3x2x1 | ANTs 2.6.5.dev1 | pig |
| ben | multi-species | deep learning | human (validated), macaque (validated), marmoset (validated), mouse (validated), rat (validated) | mouse, rat, marmoset, macaque, human | rat: Rat-T2WI-94T-CAMRI, check RIA; mouse: Mouse_T2WI_7T, RIA; marmoset: Marmoset_T2WI_94T, RPI; macaque: Macaque-T1WI, RPI; human: Human_UKB_tune, RPI; rabbit: closest-species fallback Rat-T2WI-94T-CAMRI, RIA (weight README); pig: closest-species fallback Macaque-T1WI, RPI; dog: closest-species fallback Macaque-T1WI, RPI | yu02019/BEN e2fe902 |  |
| fsl_bet4animal | multi-species | classical | human (preset), macaque (preset), marmoset (preset), mouse (preset), pig (preset), rat (preset) | human, macaque, marmoset, rat, mouse, pig | human: -z 0 -R; macaque: -z 2 -R; marmoset: -z 3; rat: -z 5; mouse: -z 6; pig: -z 7 -R (mini pig); rabbit: -z 4 -R (night monkey, closest-size rule); dog: -z 2 -R (macaque, closest-size rule) | bex-fsl |  |
| pumba | multi-species | synthetic-trained | human (validated), macaque (stated), marmoset (validated), mouse (stated), rat (stated) | human, macaque, marmoset, rat, mouse, pig, rabbit, dog | human: transform_img (frozen human path); *: resize (README: 'resize is more stable'; transform_img for human) | bex-pumba |  |
| aidamri | single-species | classical | mouse (stated), rat (preset) | rat, mouse | *: LIP reorient, MICO bias (seed 0), applyBET frac 0.15 radius 45 -R (single rodent parameter set) | aswendtlab/AIDAmri preProcessing_T2 defaults |  |
| animalwarper | single-species | template/atlas | macaque (preset), mouse (preset), rat (preset) | macaque, marmoset, rat | *: @animal_warper -base <species brain template> -skullstrip <species brainmask>, -feature_size 0.5; mouse: -feature_size 0.1; pig: brain-only Benn 2020 base (help: -base NMT_*_SS) | AFNI 26.3.16 linux_rocky_8 + afni_libs |  |
| antspynet | single-species | deep learning | mouse (validated) | mouse |  | antspynet 0.3.2 mouse_brain_extraction(modality='t2') |  |
| antsxmouse | single-species | deep learning | mouse (validated) | mouse | *: N4 (shrink 2, 4x50 it, spline 20) then t2 network | ANTsXMouseBrainMapping README pipeline: N4 then mouse_brain_extraction |  |
| atlasbrex | single-species | template/atlas | macaque (validated), marmoset (validated), mouse (validated) | macaque, marmoset, mouse | *: README example -reg 1 -w 10,10,10 -f 0.2 -msk b,0.5,0,0; -vox 1 for non-human | atlasBREX afb76b8 | pig |
| bidirectional | single-species | deep learning | mouse (stated), rat (validated) | mouse | *: reorient to RSP, 2D slices on axis 3 | sidneyp/skull-stripper 35e6bb5 (Pontes-Filho 2021) |  |
| camri | single-species | deep learning | mouse (validated), rat (validated) | rat | rat: -s 0.1 (rbm documented default for rats), input reoriented to RIA; *: -s 0.1*(V/2.3 mL)^(1/3) with fixed textbook brain volumes (harness rule, NOT documented by the tool; declared a priori), in-plane grid >= 160 vox, RIA | CAMRIatUNC RodentMRISkullStripping dfa1a12 rat_brain-2d_unet |  |
| mbe | single-species | deep learning | mouse (validated) | mouse | *: max/min voxel size > 3 -> invivo_aniso -d 2 --patch_size 128, else invivo_iso (README); RAS; --pp | MouseSuite MBE 5d67d62 (SwinUNETR) |  |
| munet | single-species | deep learning | mouse (validated) | mouse | *: README defaults (multinet, bbox on, N3 off), RIA; if the bbox net finds nothing rerun with documented --boundingbox False | Hierakonpolis/MU-Net ab949d2 multinet |  |
| nbest | single-species | deep learning | macaque (stated), marmoset (stated) | macaque, marmoset | *: single continual-learning model_be (no species switch) | nBEST 1.3 (nnU-Net 1.6.6 fork) Task509 model_be fold 1, LCC |  |
| nhp | single-species | deep learning | human (validated), macaque (validated), marmoset (stated), pig (validated) | macaque, pig | pig: Site-All-T-epoch_36_update_with_Site_Pigs_09.model (README pig model); human: Site-Human-epoch_08.model; *: Site-All-T-epoch_36_update_with_Site_6_plus_7-epoch_09.model (macaque release) | HumanBrainED/NHP-BrainExtraction 975baef predict_volumes |  |
| pigbet | single-species | deep learning | pig (validated) | pig | *: fast -B bias-restored input; exact header reorient to IAL; threshold 0.5, 2-of-3 view vote | PigBET 4a188e6 (smp 0.3.3, efficientnet_pytorch 0.7.1, timm 0.9.2) |  |
| preemacs | single-species | hybrid | macaque (validated) | macaque | *: CNN only; interactive M1 preprocessing (fslview QC) not run | pGarciaS/PREEMACS c57835c monkey_deepbrain graph.pb, threshold 0.5 |  |
| rs2net | single-species | deep learning | mouse (validated), rat (validated) | rat, mouse | *: single model; tool resamples to 0.25x0.2x0.16 mm | VitoLin21/Rodent-Skull-Stripping 937e778 (nnU-Net + RSSNet) |  |
| samson | single-species | foundation model | mouse (validated) | rat, mouse | *: Full-Auto, --orientation from header, template range [4,33] (package whole-brain default) | CanalsLab/SAMson 4cda677 Full-Auto (samson-mri 1.0.0) |  |
| sherm | single-species | classical | mouse (validated), rat (validated) | rat, mouse | mouse: animal=mouse; *: animal=rat (rat for every non-mouse species); all: N3 (mri_nu_correct.mni --n 4) first, as the upstream test data | liu-yikang/SHERM-rodentSkullStrip c44afe8 (unmodified 0.85 gate) |  |
| spmmouse | single-species | template/atlas | mouse (preset) | mouse | *: mouse-C57 preset, origin at volume centre, c1+c2+c3 > 0.5 | SPMMouse (neurospin/spmmouse mirror) mouse-C57 preset |  |

# Supplementary Table 3. Claimed method–species pairs

Every explicit (validated, stated, species preset) and generic claim on its species' primary test set in standard
orientation; Supplementary Table 5 gives the quoted source of each claim. Dice: mean with failures as 0. 90°/180°
success: mean share of the 24 lossless reorientations with Dice ≥ 0.8, over all rotation-battery subjects and over
only the subjects whose upright mask is usable (the value used in Fig. 3b and the text). Oblique success: mean share
of the interpolation-valid oblique rotations with Dice ≥ 0.8. Rotation subjects: battery subjects (of which with at
least one valid oblique orientation); blank: no rotation-battery cells. Circularity audit: statuses of the scored
subjects (none: audited independent; unknown: training data not public; proven/suspected: guarded).

| Species | Method | Role | Claim | Guarded | Scans | Dice (ITT, mean) | Failure rate | 90°/180° success | 90°/180° success, upright-usable subjects | Oblique success (valid) | Rotation subjects (oblique-valid) | Circularity audit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dog | ben | multi-species | generic | no | 39 | 0.806 | 0.000 | 1.000 | 1.000 | 0.400 | 5 (5) | unknown |
| dog | nhp | single-species | generic | no | 10 | 0.785 | 0.100 | 0.692 | 0.692 | 0.517 | 5 (5) | unknown |
| dog | animalwarper | single-species | generic | no | 10 | 0.595 | 0.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| dog | pumba | multi-species | generic | no | 39 | 0.430 | 0.000 | 0.008 |  | 0.000 | 5 (5) | unknown |
| dog | ants | multi-species | generic | no | 39 | 0.299 | 0.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| dog | atlasbrex | single-species | generic | no | 10 | 0.119 | 0.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| dog | spmmouse | single-species | generic | no | 10 | 0.000 | 1.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| dog | synthstrip | human tool | generic | no | 10 | 0.000 | 1.000 | 0.000 |  | 0.000 | 5 (5) | unknown |
| human | hdbet | human tool | validated | no | 384 | 0.968 | 0.003 | 0.997 | 0.997 | 1.000 | 16 (16) | none,unknown |
| human | antspynet_human | human tool | stated | no | 384 | 0.959 | 0.000 | 1.000 | 1.000 | 0.849 | 16 (16) | unknown |
| human | afni_3dskullstrip | multi-species | stated | no | 183 | 0.959 | 0.000 | 1.000 | 1.000 | 0.911 | 15 (15) | none |
| human | ants | multi-species | stated | no | 384 | 0.958 | 0.000 | 1.000 | 1.000 | 0.775 | 10 (10) | none,unknown |
| human | robex | human tool | validated | no | 183 | 0.954 | 0.000 | 1.000 | 1.000 | 0.661 | 15 (15) | none |
| human | deepbet | human tool | validated | no | 384 | 0.951 | 0.003 | 0.997 | 0.997 | 0.833 | 16 (16) | none,unknown |
| human | deepbrain | human tool | validated | no | 384 | 0.938 | 0.005 | 0.979 | 0.979 | 0.880 | 16 (16) | unknown |
| human | evac | human tool | validated | no | 259 | 0.937 | 0.000 | 1.000 | 1.000 | 0.811 | 11 (11) | none,unknown |
| human | mindgrab | human tool | validated | no | 183 | 0.932 | 0.000 | 1.000 | 1.000 | 0.894 | 15 (15) | none,unknown |
| human | synthstrip | human tool | validated | no | 183 | 0.924 | 0.000 | 0.989 | 0.989 | 0.578 | 15 (15) | none,unknown |
| human | fs_watershed | human tool | validated | no | 183 | 0.907 | 0.000 | 1.000 | 1.000 | 0.917 | 15 (15) | none,unknown |
| human | nhp | single-species | validated | no | 22 | 0.907 | 0.045 | 1.000 | 1.000 | 1.000 | 11 (11) | unknown |
| human | pumba | multi-species | validated | no | 384 | 0.902 | 0.000 | 1.000 | 1.000 | 0.990 | 16 (16) | none,unknown |
| human | brainmage | human tool | validated | no | 384 | 0.899 | 0.010 | 0.997 | 1.000 | 0.656 | 16 (16) | unknown |
| human | fsl_bet4animal | multi-species | preset | no | 143 | 0.859 | 0.000 | 1.000 | 1.000 | 1.000 | 10 (10) | none |
| human | fastsurfer | human tool | stated | no | 384 | 0.821 | 0.138 | 1.000 | 1.000 | 0.849 | 16 (16) | unknown |
| human | bet2 | human tool | stated | no | 143 | 0.793 | 0.000 | 0.600 | 1.000 | 0.733 | 10 (10) | none |
| human | deepmri | human tool | validated | no | 326 | 0.786 | 0.138 | 1.000 | 1.000 | 0.812 | 4 (4) | unknown |
| human | fsl_bet | human tool | validated | no | 143 | 0.766 | 0.000 | 0.600 | 1.000 | 0.692 | 10 (10) | none |
| human | ben | multi-species | validated | no | 384 | 0.442 | 0.021 | 0.250 | 1.000 | 0.151 | 16 (16) | none |
| macaque | nbest | single-species | stated | no | 161 | 0.971 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (5) | unknown |
| macaque | fsl_bet4animal | multi-species | preset | no | 161 | 0.962 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (5) | none |
| macaque | nhp | single-species | validated | no | 161 | 0.957 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (5) | unknown |
| macaque | ben | multi-species | validated | no | 161 | 0.951 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (5) | unknown |
| macaque | pumba | multi-species | stated | no | 161 | 0.925 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (5) | unknown |
| macaque | preemacs | single-species | validated | no | 161 | 0.910 | 0.000 | 0.983 | 0.983 | 1.000 | 5 (5) | unknown |
| macaque | afni_3dskullstrip | multi-species | preset | no | 161 | 0.897 | 0.000 | 1.000 | 1.000 | 0.950 | 5 (5) | none |
| macaque | atlasbrex | single-species | validated | no | 161 | 0.578 | 0.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| macaque | animalwarper | single-species | preset | no | 161 | 0.533 | 0.398 | 0.319 | 0.958 | 0.306 | 3 (3) | unknown |
| macaque | synthstrip | human tool | generic | no | 10 | 0.375 | 0.600 | 1.000 | 1.000 | 0.633 | 5 (5) | unknown |
| macaque | ants | multi-species | generic | no | 161 | 0.256 | 0.248 | 0.125 | 0.125 | 0.083 | 3 (3) | unknown |
| macaque | spmmouse | single-species | generic | no | 10 | 0.000 | 1.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| marmoset | nbest | single-species | stated | no | 38 | 0.968 | 0.000 |  |  |  | 0 (0) | unknown |
| marmoset | afni_3dskullstrip | multi-species | preset | no | 38 | 0.901 | 0.000 |  |  |  | 0 (0) | none |
| marmoset | pumba | multi-species | validated | no | 38 | 0.887 | 0.000 |  |  |  | 0 (0) | unknown |
| marmoset | fsl_bet4animal | multi-species | preset | no | 38 | 0.885 | 0.000 |  |  |  | 0 (0) | none |
| marmoset | nhp | single-species | stated | no | 38 | 0.880 | 0.000 |  |  |  | 0 (0) | unknown |
| marmoset | animalwarper | single-species | generic | yes | 38 | 0.879 | 0.000 |  |  |  | 0 (0) | suspected |
| marmoset | synthstrip | human tool | generic | no | 38 | 0.876 | 0.000 |  |  |  | 0 (0) | unknown |
| marmoset | ben | multi-species | validated | no | 38 | 0.736 | 0.000 |  |  |  | 0 (0) | unknown |
| marmoset | ants | multi-species | generic | yes | 38 | 0.657 | 0.000 |  |  |  | 0 (0) | suspected |
| marmoset | atlasbrex | single-species | validated | yes | 38 | 0.504 | 0.000 |  |  |  | 0 (0) | suspected |
| marmoset | spmmouse | single-species | generic | yes | 37 | 0.071 | 0.459 |  |  |  | 0 (0) | suspected |
| mouse | rs2net | single-species | validated | no | 10 | 0.949 | 0.000 | 0.125 | 0.153 | 0.097 | 5 (5) | unknown |
| mouse | mbe | single-species | validated | no | 26 | 0.920 | 0.000 | 0.900 | 1.000 | 0.383 | 10 (10) | unknown |
| mouse | pumba | multi-species | stated | no | 26 | 0.910 | 0.000 | 0.996 | 0.996 | 0.904 | 10 (10) | unknown |
| mouse | fsl_bet4animal | multi-species | preset | no | 26 | 0.899 | 0.000 | 1.000 | 1.000 | 0.949 | 10 (10) | none |
| mouse | aidamri | single-species | stated | no | 26 | 0.893 | 0.000 | 1.000 | 1.000 | 0.037 | 6 (6) | unknown |
| mouse | sherm | single-species | validated | no | 26 | 0.824 | 0.115 | 0.653 | 0.927 | 0.712 | 6 (6) | unknown |
| mouse | camri | single-species | validated | no | 20 | 0.775 | 0.150 | 1.000 | 1.000 | 0.734 | 10 (10) | unknown |
| mouse | samson | single-species | validated | no | 26 | 0.762 | 0.000 | 0.350 | 1.000 | 0.239 | 10 (10) | unknown |
| mouse | bidirectional | single-species | stated | no | 26 | 0.728 | 0.000 | 0.200 | 1.000 | 0.204 | 10 (10) | unknown |
| mouse | spmmouse | single-species | preset | no | 26 | 0.726 | 0.000 | 0.333 | 1.000 | 0.050 | 6 (6) | unknown |
| mouse | antsxmouse | single-species | validated | no | 10 | 0.710 | 0.000 | 0.000 |  | 0.050 | 5 (5) | unknown |
| mouse | antspynet | single-species | validated | no | 10 | 0.700 | 0.000 | 0.000 |  | 0.050 | 5 (5) | unknown |
| mouse | atlasbrex | single-species | validated | no | 26 | 0.697 | 0.000 | 0.000 |  | 0.204 | 6 (6) | unknown |
| mouse | ben | multi-species | validated | no | 26 | 0.689 | 0.077 | 0.200 | 1.000 | 0.244 | 10 (10) | unknown |
| mouse | nhp | single-species | generic | no | 20 | 0.631 | 0.100 | 0.200 | 0.750 | 0.050 | 10 (10) | unknown |
| mouse | animalwarper | single-species | preset | no | 20 | 0.560 | 0.250 | 0.500 | 1.000 | 0.154 | 6 (6) | unknown |
| mouse | munet | single-species | validated | no | 26 | 0.551 | 0.000 | 0.000 |  | 0.000 | 10 (10) | unknown |
| mouse | synthstrip | human tool | generic | no | 20 | 0.436 | 0.350 | 0.200 | 1.000 | 0.080 | 10 (10) | unknown |
| mouse | ants | multi-species | generic | no | 26 | 0.432 | 0.077 | 0.174 | 0.521 | 0.000 | 6 (6) | unknown |
| pig | pigbet | single-species | validated | no | 32 | 0.929 | 0.000 | 0.992 | 0.992 | 0.267 | 5 (5) | unknown |
| pig | animalwarper | single-species | generic | no | 10 | 0.506 | 0.000 | 0.292 | 0.875 | 0.028 | 3 (3) | unknown |
| pig | fsl_bet4animal | multi-species | preset | no | 32 | 0.479 | 0.000 | 0.200 | 1.000 | 0.000 | 5 (5) | none |
| pig | ben | multi-species | generic | no | 32 | 0.211 | 0.000 | 0.000 |  | 0.000 | 5 (5) | unknown |
| pig | synthstrip | human tool | generic | no | 10 | 0.170 | 0.500 | 0.000 |  | 0.000 | 5 (5) | unknown |
| pig | pumba | multi-species | generic | no | 32 | 0.146 | 0.000 | 0.000 |  | 0.000 | 5 (5) | unknown |
| pig | nhp | single-species | validated | no | 32 | 0.084 | 0.656 | 0.000 |  | 0.000 | 5 (5) | unknown |
| pig | spmmouse | single-species | generic | no | 10 | 0.000 | 1.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| rabbit | pumba | multi-species | generic | no | 12 | 0.898 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (5) | unknown |
| rabbit | ben | multi-species | generic | no | 12 | 0.777 | 0.000 | 0.400 | 1.000 | 0.433 | 5 (5) | unknown |
| rabbit | atlasbrex | single-species | generic | no | 10 | 0.775 | 0.000 | 0.667 | 1.000 | 0.556 | 3 (3) | unknown |
| rabbit | spmmouse | single-species | generic | no | 10 | 0.420 | 0.000 | 0.000 |  | 0.000 | 3 (3) | unknown |
| rabbit | nhp | single-species | generic | no | 10 | 0.372 | 0.300 | 0.000 |  | 0.000 | 5 (5) | unknown |
| rabbit | synthstrip | human tool | generic | no | 10 | 0.323 | 0.600 | 0.600 | 1.000 | 0.517 | 5 (5) | unknown |
| rabbit | animalwarper | single-species | generic | no | 10 | 0.241 | 0.100 | 0.000 |  | 0.000 | 3 (3) | unknown |
| rabbit | ants | multi-species | generic | no | 12 | 0.019 | 0.833 | 0.000 |  | 0.000 | 3 (3) | unknown |
| rat | animalwarper | single-species | preset | no | 131 | 0.964 | 0.000 | 1.000 | 1.000 |  | 3 (0) | unknown |
| rat | atlasbrex | single-species | generic | no | 10 | 0.945 | 0.000 | 1.000 | 1.000 |  | 3 (0) | unknown |
| rat | rs2net | single-species | validated | yes | 131 | 0.939 | 0.053 | 0.025 | 0.042 | 0.000 | 5 (2) | proven |
| rat | pumba | multi-species | stated | no | 131 | 0.939 | 0.000 | 1.000 | 1.000 | 0.938 | 5 (2) | unknown |
| rat | fsl_bet4animal | multi-species | preset | no | 131 | 0.917 | 0.000 | 1.000 | 1.000 | 1.000 | 5 (2) | none |
| rat | aidamri | single-species | preset | no | 131 | 0.906 | 0.000 | 1.000 | 1.000 |  | 3 (0) | unknown |
| rat | camri | single-species | validated | yes | 131 | 0.886 | 0.053 | 1.000 | 1.000 | 0.250 | 5 (2) | suspected |
| rat | ants | multi-species | generic | no | 131 | 0.823 | 0.053 | 0.944 | 0.944 |  | 3 (0) | unknown |
| rat | ben | multi-species | validated | yes | 131 | 0.805 | 0.053 | 0.600 | 1.000 | 0.000 | 5 (2) | suspected |
| rat | samson | single-species | generic | no | 131 | 0.776 | 0.000 | 1.000 | 1.000 | 0.000 | 5 (2) | unknown |
| rat | bidirectional | single-species | validated | no | 10 | 0.614 | 0.300 | 1.000 | 1.000 | 0.250 | 5 (2) | unknown |
| rat | sherm | single-species | validated | no | 131 | 0.600 | 0.321 | 1.000 | 1.000 |  | 3 (0) | unknown |
| rat | spmmouse | single-species | generic | no | 10 | 0.495 | 0.000 | 0.000 |  |  | 3 (0) | unknown |
| rat | afni_3dskullstrip | multi-species | preset | no | 131 | 0.438 | 0.473 | 0.200 | 1.000 | 0.750 | 5 (2) | none |
| rat | nhp | single-species | generic | no | 10 | 0.340 | 0.100 | 0.025 |  | 0.000 | 5 (2) | unknown |
| rat | synthstrip | human tool | generic | no | 10 | 0.303 | 0.600 | 0.400 | 1.000 | 0.062 | 5 (2) | unknown |

# Supplementary Table 4. Protocol deviations

Verbatim from PROTOCOL.md §10.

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

# Supplementary Table 5. Species claims audit

Every non-`none` claim with its verbatim quote and source (`benchmark/audit/claims_audit.csv`). validated: quantitative evaluation on the species in the method paper; stated: paper or documentation says the tool is for the species; species_mode: documented species preset, flag, checkpoint or template; generic: only a statement such as "any species" covers it.

| Method | Species | Claim | Quote | Source |
|---|---|---|---|---|
| afni_3dskullstrip | human | stated | Vanilla mode, should work for most datasets. | AFNI 3dSkullStrip -help, https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dSkullStrip.html ('Common examples of usage'); also '-spatnorm_dxyz… For human brains, use DXYZ of 1.0' |
| afni_3dskullstrip | macaque | species_mode | -monkey: the brain of a monkey. | AFNI 3dSkullStrip -help, https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dSkullStrip.html (Optional Parameters) |
| afni_3dskullstrip | marmoset | species_mode | -marmoset: the brain of a marmoset. this one was tested on one dataset and may not work with non default options. Check your results! | AFNI 3dSkullStrip -help, https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dSkullStrip.html (Optional Parameters) |
| afni_3dskullstrip | rat | species_mode | -rat: the brain of a rat. By default, no_touchup is used with the rat. | AFNI 3dSkullStrip -help, https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dSkullStrip.html (Optional Parameters) |
| aidamri | mouse | stated | AIDAmri runs the FMRIB Software Library (FSL) tool BET with the options -r set to the brain radius in mm and -R for an “robust” iterative estimation of the brain center. | Pallast et al. 2019 Front Neuroinform 13:42 doi:10.3389/fninf.2019.00042, Methods "Bias-Field Correction and Brain Extraction" |
| aidamri | rat | species_mode | `rat` – a dedicated branch for rat MRI data, including modified atlas and template versions optimized for rat brain imaging and analysis. Note: that this branch is based on AIDAmri version 2. | ~/bex-grg1/repos/AIDAmri/README.md L64 (https://github.com/Aswendt-Lab/AIDAmri) |
| animalwarper | dog | generic | Here we introduce @animal_warper, a new AFNI program for alignment of one animal’s MRI with another MRI, typically a species-specific template | Jung et al. 2021 NeuroImage 235:117997 doi:10.1016/j.neuroimage.2021.117997 (PMC9272767), Introduction/@animal_warper section |
| animalwarper | macaque | species_mode | -input  macaque1+orig  -base   ../NMT.nii.gz … + See the MACAQUE_DEMO_* demos for examples in using the program | AFNI @animal_warper -help (https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/programs/alpha/@animal_warper_sphx.html) (examples section; -feature_size; MACAQUE_DEMO) |
| animalwarper | marmoset | generic | Here we introduce @animal_warper, a new AFNI program for alignment of one animal’s MRI with another MRI, typically a species-specific template | Jung et al. 2021 NeuroImage 235:117997 doi:10.1016/j.neuroimage.2021.117997 (PMC9272767), Introduction/@animal_warper section |
| animalwarper | mouse | species_mode | -feature_size mm    :set size in mm for affine alignment. Use about 0.1 for mouse, 0.5 for macaque or rat. (def: 0.5) | AFNI @animal_warper -help (https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/programs/alpha/@animal_warper_sphx.html), -feature_size option |
| animalwarper | pig | generic | Here we introduce @animal_warper, a new AFNI program for alignment of one animal’s MRI with another MRI, typically a species-specific template | Jung et al. 2021 NeuroImage 235:117997 doi:10.1016/j.neuroimage.2021.117997 (PMC9272767), Introduction/@animal_warper section |
| animalwarper | rabbit | generic | Here we introduce @animal_warper, a new AFNI program for alignment of one animal’s MRI with another MRI, typically a species-specific template | Jung et al. 2021 NeuroImage 235:117997 doi:10.1016/j.neuroimage.2021.117997 (PMC9272767), Introduction/@animal_warper section |
| animalwarper | rat | species_mode | -feature_size mm    :set size in mm for affine alignment. Use about 0.1 for mouse, 0.5 for macaque or rat. (def: 0.5) | AFNI @animal_warper -help (https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/programs/alpha/@animal_warper_sphx.html), -feature_size option |
| ants | dog | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| ants | human | stated | The default does not search left-right translations because the brain is usually well-centered along this dimension in human images. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L162-165); Tustison et al. 2014 NeuroImage 99:166-179 (human cohorts) |
| ants | macaque | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| ants | marmoset | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| ants | mouse | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| ants | pig | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| ants | rabbit | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| ants | rat | generic | `basename $0` performs template-based brain extraction. | antsBrainExtraction.sh usage text (bex-ants env, ~/miniconda3/envs/bex-ants/bin/antsBrainExtraction.sh L101) |
| antspynet | mouse | validated | Figure 8 summarizes the whole-brain overlap between manually segmented reference masks and the predicted segmentations for all 84 images in the evaluation cohort. The proposed network demonstrates excellent performance in brain extraction across a wide age range. | Tustison et al. 2025 "The ANTsX ecosystem for mapping the mouse brain", Nat Commun 16:11548, doi:10.1038/s41467-025-66741-5, Results (mouse brain extraction), Fig. 8 |
| antspynet_human | human | stated | One such comprehensive application is a deep learning analog for generating cortical thickness data from structural T1-weighted brain MRI | Tustison et al. 2021 Sci Rep 11:9068, doi:10.1038/s41598-021-87564-6, Abstract; antspynet/utilities/brain_extraction.py docstring ("t1": T1-weighted MRI---ANTs-trained; "t1infant") |
| antsxmouse | mouse | validated | Figure 8 summarizes the whole-brain overlap between manually segmented reference masks and the predicted segmentations for all 84 images in the evaluation cohort. The proposed network demonstrates excellent performance in brain extraction across a wide age range. | Tustison et al. 2025 "The ANTsX ecosystem for mapping the mouse brain", Nat Commun 16:11548, doi:10.1038/s41467-025-66741-5, Results (mouse brain extraction), Fig. 8 |
| atlasbrex | dog | generic | We proposed a generic template-derived approach for (semi-) automated brain extraction in animal MRI studies and evaluated our implementation with different animal models (macaque, marmoset, rodent) | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Abstract |
| atlasbrex | macaque | validated | For quantitative evaluation, image datasets from infant (n = 8, 0.5–1 months, T1/T2) and juvenile (n = 8, 24–36 months, T1/T2) rhesus macaques, juvenile marmosets (n = 6, 6–12 months, T1), adult marmosets (n = 5, T2) and adult mice (n = 6, T2) were used. | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Methods 'Evaluation of atlasBREX'; Results 'Evaluation with infant and juvenile rhesus macaques' (Jaccard) |
| atlasbrex | marmoset | validated | For quantitative evaluation, image datasets from infant (n = 8, 0.5–1 months, T1/T2) and juvenile (n = 8, 24–36 months, T1/T2) rhesus macaques, juvenile marmosets (n = 6, 6–12 months, T1), adult marmosets (n = 5, T2) and adult mice (n = 6, T2) were used. | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Results 'Evaluation with juvenile and adult marmosets' |
| atlasbrex | mouse | validated | For quantitative evaluation, image datasets from infant (n = 8, 0.5–1 months, T1/T2) and juvenile (n = 8, 24–36 months, T1/T2) rhesus macaques, juvenile marmosets (n = 6, 6–12 months, T1), adult marmosets (n = 5, T2) and adult mice (n = 6, T2) were used. | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Results 'Evaluation with adult mice' |
| atlasbrex | pig | generic | We proposed a generic template-derived approach for (semi-) automated brain extraction in animal MRI studies and evaluated our implementation with different animal models (macaque, marmoset, rodent) | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Abstract |
| atlasbrex | rabbit | generic | We proposed a generic template-derived approach for (semi-) automated brain extraction in animal MRI studies and evaluated our implementation with different animal models (macaque, marmoset, rodent) | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Abstract |
| atlasbrex | rat | generic | We proposed a generic template-derived approach for (semi-) automated brain extraction in animal MRI studies and evaluated our implementation with different animal models (macaque, marmoset, rodent) | Lohmeier et al. 2019 Sci Rep 9:12219 doi:10.1038/s41598-019-48489-3, Abstract |
| ben | dog | generic | BEN outperforms traditional SOTA methods and advantageously adapts to datasets from diverse domains across multiple species | repo BEN/README.md L62 |
| ben | human | validated | We have evaluated BEN on 18 independent datasets, including 783 rodent MRI scans, 246 nonhuman primate MRI scans, and 4601 human MRI scans, covering five species, four modalities, and six MR scanners… | Yu et al. 2022 eLife 11:e81217, doi:10.7554/eLife.81217 (PMC9937657) Abstract; Fig. 4 (Dice vs toolboxes); repo BEN/dataset_release/README.md L21-22,49-56 |
| ben | macaque | validated | We have evaluated BEN on 18 independent datasets, including 783 rodent MRI scans, 246 nonhuman primate MRI scans, and 4601 human MRI scans, covering five species, four modalities, and six MR scanners… | Yu et al. 2022 eLife 11:e81217, doi:10.7554/eLife.81217 (PMC9937657) Abstract; Fig. 3-4; repo BEN/dataset_release/README.md L19-20,49-54 |
| ben | marmoset | validated | We have evaluated BEN on 18 independent datasets, including 783 rodent MRI scans, 246 nonhuman primate MRI scans, and 4601 human MRI scans, covering five species, four modalities, and six MR scanners… | Yu et al. 2022 eLife 11:e81217, doi:10.7554/eLife.81217 (PMC9937657) Abstract; Fig. 3-4; repo BEN/dataset_release/README.md L49-52 |
| ben | mouse | validated | We have evaluated BEN on 18 independent datasets, including 783 rodent MRI scans, 246 nonhuman primate MRI scans, and 4601 human MRI scans, covering five species, four modalities, and six MR scanners… | Yu et al. 2022 eLife 11:e81217, doi:10.7554/eLife.81217 (PMC9937657) Abstract; Figs. 2-4; repo BEN/dataset_release/README.md L16,49-56; BEN/README.md L204 |
| ben | pig | generic | BEN outperforms traditional SOTA methods and advantageously adapts to datasets from diverse domains across multiple species | repo BEN/README.md L62 |
| ben | rabbit | generic | BEN outperforms traditional SOTA methods and advantageously adapts to datasets from diverse domains across multiple species | repo BEN/README.md L62 |
| ben | rat | validated | We have evaluated BEN on 18 independent datasets, including 783 rodent MRI scans, 246 nonhuman primate MRI scans, and 4601 human MRI scans, covering five species, four modalities, and six MR scanners… | Yu et al. 2022 eLife 11:e81217, doi:10.7554/eLife.81217 (PMC9937657) Abstract; Fig. 3-4; repo BEN/README.md L178 ('Species: Mouse -> Rat'); dataset_release/README.md L17-18,49-55 |
| bet2 | human | stated | M. Jenkinson, M. Pechaud, and S. Smith. BET2: MR-based estimation of brain, skull and scalp surfaces. In Eleventh Annual Meeting of the Organization for Human Brain Mapping, 2005 | FSL BET docs, References section, https://fsl.fmrib.ox.ac.uk/fsl/docs/structural/bet.html |
| bidirectional | mouse | stated | Segmentation of mouse brain fMRI | ~/bex-grg1/repos/skull-stripper/README.md L2 |
| bidirectional | rat | validated | 62 fMRI datasets from 31 McGill-R-thy-App rats were acquired on a 7T Biospec 70/30 (Bruker BioSpin) preclin- ical scanner | Pontes-Filho et al., arXiv:1912.01359 v2 (published as conference paper 2021/2022), Sec. III.A and Table I |
| brainmage | human | validated | We identified a large retrospective multi-institutional dataset of n=3340 mpMRI brain tumor scans, with manually-inspected and approved gold-standard segmentations | Thakur et al. 2020 NeuroImage 220:117081, doi:10.1016/j.neuroimage.2020.117081, Abstract (PMC7597856) |
| camri | mouse | validated | our approach achieved superior averaged Dice similarity coefficient to ground truth T2-weighted rapid acquisition with relaxation enhancement and T2∗-weighted echo planar imaging data in both rats and mice | Hsu et al. 2020 Front Neurosci 14:568614, doi:10.3389/fnins.2020.568614 (PMC7575753), Abstract |
| camri | rat | validated | our approach achieved superior averaged Dice similarity coefficient to ground truth T2-weighted rapid acquisition with relaxation enhancement and T2∗-weighted echo planar imaging data in both rats and mice | Hsu et al. 2020 Front Neurosci 14:568614, doi:10.3389/fnins.2020.568614 (PMC7575753), Abstract |
| deepbet | human | validated | deepbet sets a novel state-of-the-art performance during cross-dataset validation with a median Dice score (DSC) of 99.0 on unseen datasets | Fisch et al. 2024 Comput Biol Med, doi:10.1016/j.compbiomed.2024.108845, Abstract (Results) |
| deepbrain | human | validated | `Extractor` achieves state-of-the art accuracy > **0.97 Dice metric** on the test set that is compound with a subset of entries from the [CC359 dataset]…, [NFBS dataset]… and [ADNI dataset] | deepbrain README.md line 40 (github.com/iitzco/deepbrain) |
| deepmri | human | validated | demonstrated on a challenging clinical data set containing brain tumors (N=53), where our approach significantly outperforms six commonly used tools with a mean Dice score of 95.19 | Kleesiek et al. 2016 NeuroImage 129:460-469, doi:10.1016/j.neuroimage.2016.01.024, Abstract |
| evac | human | validated | …it is not a simple segmentation problem due to the complex structure of the brain and human head. … EVAC+ achieves a high and stable Dice Coefficient and Jaccard Index along with a desirable lower surface distance. | Park, Fadnavis, Garyfallidis 2024 Commun Med 4:29, doi:10.1038/s43856-024-00452-8; arXiv:2206.02837 Abstract |
| fastsurfer | human | stated | we propose a fast and accurate deep learning based neuroimaging pipeline for the automated processing of structural human brain MRI scans | Henschel et al. 2020 NeuroImage 219:117012, doi:10.1016/j.neuroimage.2020.117012, Abstract (PMC7898243) |
| fs_watershed | human | validated | The algorithm first localizes a single white matter voxel in a T1-weighted MRI image … may erode parts of the cortex that abut bright nonbrain structures such as the eye sockets … Studies by our group and others outperform other publicly available skull-stripping tools. | Ségonne et al. 2004 NeuroImage 22:1060-1075, doi:10.1016/j.neuroimage.2004.03.032, Abstract |
| fsl_bet | human | validated | We describe the new method and give examples of results and the results of extensive quantitative testing against "gold-standard" hand segmentations, and two other popular automated methods. | Smith 2002 Hum Brain Mapp 17:143-155, doi:10.1002/hbm.10062, Abstract (PMC6871816) |
| fsl_bet4animal | human | species_mode | 0: Human        (xscale = 1.0,  yscale = 1.0,  zscale = 1.0,  radius = 75) | FSL bet4animal usage text (bex-fsl conda env on grg1, `bet4animal` no args), lines 29-36 |
| fsl_bet4animal | macaque | species_mode | 2: Macaque      (xscale = 2.0,  yscale = 1.6,  zscale = 2.2,  radius = 35) | FSL bet4animal usage text (bex-fsl conda env on grg1, `bet4animal` no args), lines 29-36 |
| fsl_bet4animal | marmoset | species_mode | 3: Marmoset     (xscale = 5.0,  yscale = 3.0,  zscale = 5.0,  radius = 12) | FSL bet4animal usage text (bex-fsl conda env on grg1, `bet4animal` no args), lines 29-36 |
| fsl_bet4animal | mouse | species_mode | 6: Mouse        (xscale = 16.0, yscale = 12.0, zscale = 20.0, radius =  5) | FSL bet4animal usage text (bex-fsl conda env on grg1, `bet4animal` no args), lines 29-36 |
| fsl_bet4animal | pig | species_mode | 7: Mini pig     (xscale = 3.0,  yscale = 2.6,  zscale = 2.6,  radius = 25) | FSL bet4animal usage text (bex-fsl conda env on grg1, `bet4animal` no args), lines 29-36 |
| fsl_bet4animal | rat | species_mode | 5: Rat          (xscale = 8.0,  yscale = 6.0,  zscale = 10.0, radius = 10) | FSL bet4animal usage text (bex-fsl conda env on grg1, `bet4animal` no args), lines 29-36 |
| hdbet | human | validated | We demonstrate that HD-BET outperforms six popular, publicly available brain extraction algorithms in several large-scale neuroimaging datasets … with median improvements of +1.16 to +2.50 points for the Dice coefficient | Isensee et al. 2019 Hum Brain Mapp 40:4952-4964, doi:10.1002/hbm.24750, Abstract (PMC6865732) |
| mbe | mouse | validated | Overall, our proposed method achieved average Dice scores on the order of 0.98 and average HD95 measures on the order of 100 µm when compared to the manually-labeled brain masks. | Kim et al. 2024 bioRxiv doi:10.1101/2024.09.03.611106 v1, Abstract |
| mindgrab | human | validated | The validation dataset was derived from the multimodal benchmark compiled for SynthStrip evaluation, comprising 606 adult images from eight public datasets | Fani et al. 2025 arXiv:2506.11860, Sec. 2.3 Evaluation Datasets |
| munet | mouse | validated | We tested MU-Net with an unusually large dataset combining several independent studies consisting of 1,782 mouse brain MRI volumes… and measured average Dice scores of 0.906 (striati), 0.937 (cortex), and 0.978 (brain mask). | De Feo et al. 2021 NeuroImage 229:117734 doi:10.1016/j.neuroimage.2021.117734; preprint bioRxiv doi:10.1101/2020.02.25.964015 v2, Abstract |
| nbest | macaque | stated | * more than ten species, including macaque, chimpanzee, marmoset, etc. | https://github.com/TaoZhong11/nBEST README.md (Introduction); Zhong et al. 2024 NeuroImage 295:120652 doi:10.1016/j.neuroimage.2024.120652 abstract |
| nbest | marmoset | stated | * more than ten species, including macaque, chimpanzee, marmoset, etc. | https://github.com/TaoZhong11/nBEST README.md (Introduction); Zhong et al. 2024 NeuroImage 295:120652 doi:10.1016/j.neuroimage.2024.120652 abstract |
| nhp | dog | generic | You can use the model we provided to custimize the model for your own dataset (even across species). | ~/bex-grg1/repos/NHP-BrainExtraction/README.md line 45 |
| nhp | human | validated | S4 demonstrates the sum of loss on the training set and the mean Dice coefficients across human participants on the validation set for each epoch. | Wang et al. 2021 NeuroImage 235:118001 doi:10.1016/j.neuroimage.2021.118001 (PMC8529630), Results (human pre-trained model), Fig. S4 |
| nhp | macaque | validated | Most brain extraction tools have been designed for and applied to human data and are often challenged by non-human primates (NHP) data … Next, we transferred the pre-trained human model to build the macaque model using Macaque Dataset I | Wang et al. 2021 NeuroImage 235:118001 doi:10.1016/j.neuroimage.2021.118001 (PMC8529630), Methods/Results (Dice on 30 macaques, T- vs NoT-model); ~/bex-grg1/repos/NHP-BrainExtraction/README.md line 7 |
| nhp | marmoset | stated | We further updated our 12+7 macaque model using one manually edited marmoset … The updated model succeeded in the rest of the 4 marmosets from the same site (Fig. 7D) | Wang et al. 2021 NeuroImage 235:118001 doi:10.1016/j.neuroimage.2021.118001 (PMC8529630), section 'Applications of U-net transfer-learning model to chimpanzee, marmoset and pig samples', Fig. 7 |
| nhp | mouse | generic | You can use the model we provided to custimize the model for your own dataset (even across species). | ~/bex-grg1/repos/NHP-BrainExtraction/README.md line 45 |
| nhp | pig | validated | With the addition of training data from 3 pigs, the transferred model achieved a Dice coefficient ≥ 0.93 in the remaining 2 pigs | Wang et al. 2021 NeuroImage 235:118001 doi:10.1016/j.neuroimage.2021.118001 (PMC8529630), Applications section, Fig. 7; ~/bex-grg1/repos/NHP-BrainExtraction/README.md line 55 (pig model Site-All-T-epoch_36_update_with_Site_Pigs_09.model) |
| nhp | rabbit | generic | You can use the model we provided to custimize the model for your own dataset (even across species). | ~/bex-grg1/repos/NHP-BrainExtraction/README.md line 45 |
| nhp | rat | generic | You can use the model we provided to custimize the model for your own dataset (even across species). | ~/bex-grg1/repos/NHP-BrainExtraction/README.md line 45 |
| pigbet | pig | validated | PigBET achieved high segmentation accuracy on the primary test set with a mean Dice coefficient of 0.981 ± 0.004… With transfer learning, it maintained robust performance across modalities and ages: Dice=0.975–0.982 | Li et al. 2025 Brain Organoid Syst Neurosci J, doi:10.1016/j.bosn.2025.07.001, Abstract (via OpenAlex; full text paywalled/blocked) |
| preemacs | macaque | validated | Fig. 2A shows values of Dice, Sensitivity and Specificity for 126 masks obtained with PREEMACS brainmask tool. … mean (±SEM) for Dice of 0.97 ± 0.009 | García-Saldívar et al. 2021 NeuroImage 227:117671 doi:10.1016/j.neuroimage.2020.117671, Results §3.1 'PREEMACS brainmask tool', Fig. 2A, Table 2 (126 macaques, 18 sites; PRIME-DE, UNAM-INB, UNC-Wisconsin) |
| pumba | dog | generic | In theory, these assumptions should be able to cover any modality, mammalian species and pathology. | arXiv:2505.07159v1 (Park et al. 2025) §3.1 Assumptions, p.7 |
| pumba | human | validated | In Fig. 3 we evaluate our method using TCGA [17, 18], MINDS [13] and LPBA40 [16] dataset. | arXiv:2505.07159v1 (Park et al. 2025) §4.1, p.9-10, Fig. 3 |
| pumba | macaque | stated | …we include IXI [12] for multi-modal human adult data, BORDEUX24 from the NHP dataset [43] for macaque brains, mouse and rat brains from the CAMRI dataset [15]… | arXiv:2505.07159v1 (Park et al. 2025) §4.2 Qualitative results, p.10, Fig. 6 |
| pumba | marmoset | validated | Our method shows comparable results, while showing the highest accuracy in marmoset data. | arXiv:2505.07159v1 (Park et al. 2025) §4.1, p.10, Fig. 3 (MINDS row) |
| pumba | mouse | stated | …mouse and rat brains from the CAMRI dataset [15] and individually gathered mouse brains. | arXiv:2505.07159v1 (Park et al. 2025) §4.2, p.10, Figs. 5-6; Appendix B |
| pumba | pig | generic | In theory, these assumptions should be able to cover any modality, mammalian species and pathology. | arXiv:2505.07159v1 (Park et al. 2025) §3.1 Assumptions, p.7 |
| pumba | rabbit | generic | In theory, these assumptions should be able to cover any modality, mammalian species and pathology. | arXiv:2505.07159v1 (Park et al. 2025) §3.1 Assumptions, p.7 |
| pumba | rat | stated | …mouse and rat brains from the CAMRI dataset [15] and individually gathered mouse brains. | arXiv:2505.07159v1 (Park et al. 2025) §4.2, p.10, Fig. 5 |
| robex | human | validated | ROBEX was compared with six other popular, publicly available methods (BET, BSE, FreeSurfer, AFNI, BridgeBurner, and GCUT) on three publicly available datasets (IBSR, LPBA40, and OASIS, 137 scans in total)… | Iglesias et al. 2011 IEEE TMI 30:1617-1634, doi:10.1109/TMI.2011.2138152, Abstract |
| rs2net | mouse | validated | we have developed a lightweight framework based on Swin-UNETR to automate the skull stripping process in MRI scans of mice and rats… resulting in a preliminary mean Dice coefficient of 0.9914. | Lin et al. 2024 NeuroImage 298:120769, doi:10.1016/j.neuroimage.2024.120769, Abstract |
| rs2net | rat | validated | we have developed a lightweight framework based on Swin-UNETR to automate the skull stripping process in MRI scans of mice and rats… resulting in a preliminary mean Dice coefficient of 0.9914. | Lin et al. 2024 NeuroImage 298:120769, doi:10.1016/j.neuroimage.2024.120769, Abstract |
| samson | mouse | validated | We validated SAMson on multi-center preclinical MRI datasets from mice, demonstrating operator-independent segmentation results closely matching manually created masks by an expert. | Panadero Soler et al. 2024 bioRxiv doi:10.1101/2024.03.07.583982 v2, Abstract; datasets D1-D3 (Methods) |
| samson | rat | generic | Scope: coronal-slice mouse (and rat-like) magnitude images in NIfTI format | ~/bex-grg1/repos/SAMson/package/SOFTWARE_DOCUMENTATION.md L13; also README.md L1 title "Brain Extraction Tool for Rodents" |
| sherm | mouse | validated | This method, along with four other state-of-the-art rodent brain extraction methods, were benchmarked on four separate datasets including both rat and mouse MRI images. | Liu et al. 2020 "Automatic Brain Extraction for Rodent MRI Images", Neuroinformatics 18:395-406, doi:10.1007/s12021-020-09453-z (PMC7343626), Abstract; Jaccard results Sec. 3 |
| sherm | rat | validated | This method, along with four other state-of-the-art rodent brain extraction methods, were benchmarked on four separate datasets including both rat and mouse MRI images. | Liu et al. 2020 "Automatic Brain Extraction for Rodent MRI Images", Neuroinformatics 18:395-406, doi:10.1007/s12021-020-09453-z (PMC7343626), Abstract; Jaccard results Sec. 3 |
| spmmouse | dog | generic | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2 |
| spmmouse | macaque | generic | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2 |
| spmmouse | marmoset | generic | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2 |
| spmmouse | mouse | species_mode | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2; shipped preset ~/bex-grg1/repos/spmmouse/mouse-C57.mat and tpm/ (greyr62/whiter62/csfr62) |
| spmmouse | pig | generic | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2 |
| spmmouse | rabbit | generic | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2 |
| spmmouse | rat | generic | %SPMMouse - toolbox for SPM for animal brains | ~/bex-grg1/repos/spmmouse/spmmouse.m line 2 |
| synthstrip | dog | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |
| synthstrip | human | validated | We demonstrate the efficacy of SynthStrip for a diverse set of image acquisitions and resolutions across subject populations, ranging from newborn to adult. | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, Abstract (PMC9465771); test data in Sec. 3.4 |
| synthstrip | macaque | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |
| synthstrip | marmoset | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |
| synthstrip | mouse | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |
| synthstrip | pig | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |
| synthstrip | rabbit | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |
| synthstrip | rat | generic | SynthStrip: Skull-Stripping for Any Brain Image | Hoopes et al. 2022 NeuroImage 260:119474, doi:10.1016/j.neuroimage.2022.119474, title |

# Supplementary Table 6. Explicit claims per dataset

Every explicit claim scored separately on each dataset of its species primary test set (unguarded subjects; mean Dice with failures as 0). Claims the pre-run registry did not declare (for example the NHP U-Net on human) were run on the out-of-domain subset of ten subjects per dataset, so their scan counts are smaller.

| Species | Method | Dataset | Modality | Scans | Dice (ITT, mean) | Failure rate |
|---|---|---|---|---|---|---|
| human | afni_3dskullstrip | IBSR_v2 | T1w | 18 | 0.955 | 0.000 |
| human | afni_3dskullstrip | LPBA40 | T1w | 40 | 0.941 | 0.000 |
| human | afni_3dskullstrip | NFBS | T1w | 125 | 0.965 | 0.000 |
| human | ants | IBSR_v2 | T1w | 18 | 0.974 | 0.000 |
| human | ants | LPBA40 | T1w | 40 | 0.974 | 0.000 |
| human | ants | NFBS | T1w | 125 | 0.956 | 0.000 |
| human | ants | SynthStrip | T1w | 201 | 0.954 | 0.000 |
| human | antspynet_human | IBSR_v2 | T1w | 18 | 0.968 | 0.000 |
| human | antspynet_human | LPBA40 | T1w | 40 | 0.975 | 0.000 |
| human | antspynet_human | NFBS | T1w | 125 | 0.955 | 0.000 |
| human | antspynet_human | SynthStrip | T1w | 201 | 0.958 | 0.000 |
| human | ben | IBSR_v2 | T1w | 18 | 0.522 | 0.056 |
| human | ben | LPBA40 | T1w | 40 | 0.802 | 0.000 |
| human | ben | NFBS | T1w | 125 | 0.227 | 0.000 |
| human | ben | SynthStrip | T1w | 201 | 0.498 | 0.035 |
| human | bet2 | IBSR_v2 | T1w | 18 | 0.972 | 0.000 |
| human | bet2 | NFBS | T1w | 125 | 0.767 | 0.000 |
| human | brainmage | IBSR_v2 | T1w | 18 | 0.933 | 0.000 |
| human | brainmage | LPBA40 | T1w | 40 | 0.942 | 0.000 |
| human | brainmage | NFBS | T1w | 125 | 0.933 | 0.000 |
| human | brainmage | SynthStrip | T1w | 201 | 0.867 | 0.020 |
| human | deepbet | IBSR_v2 | T1w | 18 | 0.969 | 0.000 |
| human | deepbet | LPBA40 | T1w | 40 | 0.968 | 0.000 |
| human | deepbet | NFBS | T1w | 125 | 0.942 | 0.000 |
| human | deepbet | SynthStrip | T1w | 201 | 0.951 | 0.005 |
| human | deepbrain | IBSR_v2 | T1w | 18 | 0.967 | 0.000 |
| human | deepbrain | LPBA40 | T1w | 40 | 0.967 | 0.000 |
| human | deepbrain | NFBS | T1w | 125 | 0.978 | 0.000 |
| human | deepbrain | SynthStrip | T1w | 201 | 0.905 | 0.010 |
| human | deepmri | NFBS | T1w | 125 | 0.968 | 0.000 |
| human | deepmri | SynthStrip | T1w | 201 | 0.673 | 0.224 |
| human | evac | IBSR_v2 | T1w | 18 | 0.944 | 0.000 |
| human | evac | LPBA40 | T1w | 40 | 0.954 | 0.000 |
| human | evac | SynthStrip | T1w | 201 | 0.933 | 0.000 |
| human | fastsurfer | IBSR_v2 | T1w | 18 | 0.977 | 0.000 |
| human | fastsurfer | LPBA40 | T1w | 40 | 0.975 | 0.000 |
| human | fastsurfer | NFBS | T1w | 125 | 0.954 | 0.000 |
| human | fastsurfer | SynthStrip | T1w | 201 | 0.694 | 0.264 |
| human | fs_watershed | IBSR_v2 | T1w | 18 | 0.929 | 0.000 |
| human | fs_watershed | LPBA40 | T1w | 40 | 0.922 | 0.000 |
| human | fs_watershed | NFBS | T1w | 125 | 0.899 | 0.000 |
| human | fsl_bet | IBSR_v2 | T1w | 18 | 0.961 | 0.000 |
| human | fsl_bet | NFBS | T1w | 125 | 0.738 | 0.000 |
| human | fsl_bet4animal | IBSR_v2 | T1w | 18 | 0.963 | 0.000 |
| human | fsl_bet4animal | NFBS | T1w | 125 | 0.844 | 0.000 |
| human | hdbet | IBSR_v2 | T1w | 18 | 0.970 | 0.000 |
| human | hdbet | LPBA40 | T1w | 40 | 0.981 | 0.000 |
| human | hdbet | NFBS | T1w | 125 | 0.987 | 0.000 |
| human | hdbet | SynthStrip | T1w | 201 | 0.954 | 0.005 |
| human | mindgrab | IBSR_v2 | T1w | 18 | 0.958 | 0.000 |
| human | mindgrab | LPBA40 | T1w | 40 | 0.960 | 0.000 |
| human | mindgrab | NFBS | T1w | 125 | 0.920 | 0.000 |
| human | nhp | IBSR_v2 | T1w | 10 | 0.938 | 0.000 |
| human | nhp | LPBA40 | T1w | 10 | 0.962 | 0.000 |
| human | nhp | SynthStrip | T1w | 2 | 0.474 | 0.500 |
| human | pumba | IBSR_v2 | T1w | 18 | 0.936 | 0.000 |
| human | pumba | LPBA40 | T1w | 40 | 0.902 | 0.000 |
| human | pumba | NFBS | T1w | 125 | 0.902 | 0.000 |
| human | pumba | SynthStrip | T1w | 201 | 0.899 | 0.000 |
| human | robex | IBSR_v2 | T1w | 18 | 0.950 | 0.000 |
| human | robex | LPBA40 | T1w | 40 | 0.968 | 0.000 |
| human | robex | NFBS | T1w | 125 | 0.951 | 0.000 |
| human | synthstrip | IBSR_v2 | T1w | 18 | 0.953 | 0.000 |
| human | synthstrip | LPBA40 | T1w | 40 | 0.953 | 0.000 |
| human | synthstrip | NFBS | T1w | 125 | 0.911 | 0.000 |
| macaque | afni_3dskullstrip | uncw | T1w | 161 | 0.897 | 0.000 |
| macaque | animalwarper | uncw | T1w | 161 | 0.533 | 0.398 |
| macaque | atlasbrex | uncw | T1w | 161 | 0.578 | 0.000 |
| macaque | ben | uncw | T1w | 161 | 0.951 | 0.000 |
| macaque | fsl_bet4animal | uncw | T1w | 161 | 0.962 | 0.000 |
| macaque | nbest | uncw | T1w | 161 | 0.971 | 0.000 |
| macaque | nhp | uncw | T1w | 161 | 0.957 | 0.000 |
| macaque | preemacs | uncw | T1w | 161 | 0.910 | 0.000 |
| macaque | pumba | uncw | T1w | 161 | 0.925 | 0.000 |
| marmoset | afni_3dskullstrip | na216 | T1w | 19 | 0.871 | 0.000 |
| marmoset | afni_3dskullstrip | na216_T2w | T2w | 19 | 0.931 | 0.000 |
| marmoset | ben | na216 | T1w | 19 | 0.560 | 0.000 |
| marmoset | ben | na216_T2w | T2w | 19 | 0.911 | 0.000 |
| marmoset | fsl_bet4animal | na216 | T1w | 19 | 0.856 | 0.000 |
| marmoset | fsl_bet4animal | na216_T2w | T2w | 19 | 0.913 | 0.000 |
| marmoset | nbest | na216 | T1w | 19 | 0.968 | 0.000 |
| marmoset | nbest | na216_T2w | T2w | 19 | 0.967 | 0.000 |
| marmoset | nhp | na216 | T1w | 19 | 0.898 | 0.000 |
| marmoset | nhp | na216_T2w | T2w | 19 | 0.861 | 0.000 |
| marmoset | pumba | na216 | T1w | 19 | 0.858 | 0.000 |
| marmoset | pumba | na216_T2w | T2w | 19 | 0.916 | 0.000 |
| mouse | aidamri | camri_ds002868 | T2w_RARE | 16 | 0.902 | 0.000 |
| mouse | aidamri | neat_c57bl | T2star_invivo_MRM | 10 | 0.881 | 0.000 |
| mouse | animalwarper | camri_ds002868 | T2w_RARE | 10 | 0.935 | 0.000 |
| mouse | animalwarper | neat_c57bl | T2star_invivo_MRM | 10 | 0.185 | 0.500 |
| mouse | antspynet | neat_c57bl | T2star_invivo_MRM | 10 | 0.700 | 0.000 |
| mouse | antsxmouse | neat_c57bl | T2star_invivo_MRM | 10 | 0.710 | 0.000 |
| mouse | atlasbrex | camri_ds002868 | T2w_RARE | 16 | 0.827 | 0.000 |
| mouse | atlasbrex | neat_c57bl | T2star_invivo_MRM | 10 | 0.489 | 0.000 |
| mouse | ben | camri_ds002868 | T2w_RARE | 16 | 0.616 | 0.125 |
| mouse | ben | neat_c57bl | T2star_invivo_MRM | 10 | 0.807 | 0.000 |
| mouse | bidirectional | camri_ds002868 | T2w_RARE | 16 | 0.774 | 0.000 |
| mouse | bidirectional | neat_c57bl | T2star_invivo_MRM | 10 | 0.654 | 0.000 |
| mouse | camri | camri_ds002868 | T2w_RARE | 10 | 0.722 | 0.200 |
| mouse | camri | neat_c57bl | T2star_invivo_MRM | 10 | 0.829 | 0.100 |
| mouse | fsl_bet4animal | camri_ds002868 | T2w_RARE | 16 | 0.920 | 0.000 |
| mouse | fsl_bet4animal | neat_c57bl | T2star_invivo_MRM | 10 | 0.865 | 0.000 |
| mouse | mbe | camri_ds002868 | T2w_RARE | 16 | 0.913 | 0.000 |
| mouse | mbe | neat_c57bl | T2star_invivo_MRM | 10 | 0.930 | 0.000 |
| mouse | munet | camri_ds002868 | T2w_RARE | 16 | 0.629 | 0.000 |
| mouse | munet | neat_c57bl | T2star_invivo_MRM | 10 | 0.428 | 0.000 |
| mouse | pumba | camri_ds002868 | T2w_RARE | 16 | 0.936 | 0.000 |
| mouse | pumba | neat_c57bl | T2star_invivo_MRM | 10 | 0.868 | 0.000 |
| mouse | rs2net | neat_c57bl | T2star_invivo_MRM | 10 | 0.949 | 0.000 |
| mouse | samson | camri_ds002868 | T2w_RARE | 16 | 0.767 | 0.000 |
| mouse | samson | neat_c57bl | T2star_invivo_MRM | 10 | 0.754 | 0.000 |
| mouse | sherm | camri_ds002868 | T2w_RARE | 16 | 0.866 | 0.062 |
| mouse | sherm | neat_c57bl | T2star_invivo_MRM | 10 | 0.758 | 0.200 |
| mouse | spmmouse | camri_ds002868 | T2w_RARE | 16 | 0.823 | 0.000 |
| mouse | spmmouse | neat_c57bl | T2star_invivo_MRM | 10 | 0.572 | 0.000 |
| pig | fsl_bet4animal | larsen_idb5784165 | T1w | 32 | 0.479 | 0.000 |
| pig | nhp | larsen_idb5784165 | T1w | 32 | 0.084 | 0.656 |
| pig | pigbet | larsen_idb5784165 | T1w | 32 | 0.929 | 0.000 |
| rat | afni_3dskullstrip | camri_ds002870 | T2w_RARE | 131 | 0.438 | 0.473 |
| rat | aidamri | camri_ds002870 | T2w_RARE | 131 | 0.906 | 0.000 |
| rat | animalwarper | camri_ds002870 | T2w_RARE | 131 | 0.964 | 0.000 |
| rat | bidirectional | camri_ds002870 | T2w_RARE | 10 | 0.614 | 0.300 |
| rat | fsl_bet4animal | camri_ds002870 | T2w_RARE | 131 | 0.917 | 0.000 |
| rat | pumba | camri_ds002870 | T2w_RARE | 131 | 0.939 | 0.000 |
| rat | sherm | camri_ds002870 | T2w_RARE | 131 | 0.600 | 0.321 |

# Supplementary Table 7. Evaluation practice of the 36 benchmarked methods

From each method paper or official documentation, with verbatim quotes (`benchmark/audit/eval_audit.csv`; quotes truncated to 220 characters here).

| Method | Orientation tested | Independence | Reference masks | Metrics | orientation_quote | independence_quote | gt_quote | Source |
|---|---|---|---|---|---|---|---|---|
| afni_3dskullstrip | not_reported | no_training | none | none | No AFNI-authored evaluation of 3dSkullStrip found; nothing on orientation testing. | Classical surface-expansion method; no training data. | No AFNI-authored publication found that quantitatively evaluates 3dSkullStrip masks against references (Cox 1996 AFNI paper predates it; 3dSkullStrip -help describes the algorithm only). | https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dSkullStrip.html; Cox 1996 Comput Biomed Res 29:162 |
| aidamri | no | no_training | none | none | Hence, a transformation f re ( x ) is necessary to re-orientate the images in standard space. | AIDAmri runs the FMRIB Software Library (FSL) tool BET with the options -r set to the brain radius in mm and -R for an “robust” iterative estimation of the brain center. | no quantitative brain-mask evaluation; validation targets registration: 'The registration of the listed data was compared with a manually slice-wise registration performed by two independent observers' | https://doi.org/10.3389/fninf.2019.00042 (PMC6559195) Step 2 Pre-processing; Fig 2C; Table 2; Fig 7 |
| animalwarper | not_reported | no_training | none | none | No skull-stripping evaluation, so orientation was never tested. Paper only notes that datasets vary in "voxel dimension and orientation". | Registration-based: "@animal_warper can transform the template's brain mask to the native space for purposes of template-based skull stripping." | No quantitative brain-mask evaluation in the paper (the paper describes the tool and shows QC images) | https://pmc.ncbi.nlm.nih.gov/articles/PMC9272767/ (Jung et al. 2021 NeuroImage 235:117997) Sec 2 (@animal_warper) |
| ants | not_reported | no_training | not_reported | not_reported | No orientation testing found in Avants et al. 2011. | Template-based registration + segmentation; no learned training set (uses a template/prior mask). | Avants et al. 2011 (PMC3065962) evaluates similarity metrics for registration; full-text search finds no brain-extraction evaluation. Tustison et al. 2014 (doi:10.1016/j.neuroimage.2014.05.044) is closed access; could no | Avants 2011 NeuroImage doi:10.1016/j.neuroimage.2010.09.025 (PMC3065962), full text; Tustison 2014 NeuroImage doi:10.1016/j.neuroimage.2014.05.044 (paywalled, not accessed) |
| antspynet | no | independent | manual | Dice | no mention of orientation in evaluation section | we used an additional publicly available dataset that is completely independent from the data used in training the brain extraction and parcellation networks. | whole-brain overlap between manually segmented reference masks and the predicted segmentations for all 84 images in the evaluation cohort | https://doi.org/10.1038/s41467-025-66741-5 (PMC12748665) Results 'Automated brain extraction...' ; Fig 8; Methods |
| antspynet_human | no | unclear | none | none | A center-of-mass-based transformation to a standard template was used to standardize such parameters as orientation and voxel size. (header-orientation augmentation in training only) | No held-out brain-extraction test described; training: "Training data was derived from the same multi-site data described previously processed through our registration-based approach" | No quantitative brain-mask evaluation; training labels tool-derived: "processed through our registration-based approach" | https://doi.org/10.1038/s41598-021-87564-6 (PMC8079440) Methods: T1-weighted brain extraction |
| antsxmouse | no | independent | manual | Dice | no mention of orientation in evaluation section | we used an additional publicly available dataset that is completely independent from the data used in training the brain extraction and parcellation networks. | whole-brain overlap between manually segmented reference masks and the predicted segmentations for all 84 images in the evaluation cohort | https://doi.org/10.1038/s41467-025-66741-5 (PMC12748665) Fig 8; Results (brain extraction & parcellation pipeline) |
| atlasbrex | not_reported | no_training | manual | Jaccard | No mention of orientation in the evaluation section | Template built from the study cohort itself: "propagates skull-stripping of an anatomical template built from the study-cohort after rigid and non-rigid deformation to each individual subject" | "quantitative evaluation was performed with manual (hybrid) skull-stripping as reference standard and Jaccard-Index (1) as similarity metric" | https://doi.org/10.1038/s41598-019-48489-3 Methods (Statistical analysis), Results Table 1, Figs 3-6 |
| ben | not_reported | same_cohort_cv | manual | Dice;Jaccard;sensitivity;specificity;ASD;HD;HD95;volume (Bland-Altman) | Rotation used only as training augmentation: "the rotation and translation operators can imitate conditions in which the subjects are represented in diverse coordinate systems and have different head orientations." No ro | "we used fivefold cross-validation with a training/testing split of 80%/20% (194/49 out of a total of 243 scans)"; target domains: "a separate cross-validation process was performed ... with progressively larger numbers  | "The Dice scores compute the overlap between the segmentation results and manual annotations." / "high consistency between the BEN results and expert annotations." | doi:10.7554/eLife.81217 (PMC9937657), Results, Fig. 3-4, Appendix 1 tables 2-3 |
| bet2 | not_reported | no_training | none | none | FSL BET docs: no evaluation; BET2 OHBM 2005 abstract not accessible | classical surface-model method; no training data | FSL docs cite "BET2: MR-based estimation of brain, skull and scalp surfaces"; no quantitative evaluation in docs | https://fsl.fmrib.ox.ac.uk/fsl/docs/structural/bet.html (Citation section); Jenkinson, Pechaud & Smith OHBM 2005 |
| bidirectional | no | unclear | tool_derived | BCE loss;accuracy;F1(=Dice);precision;recall | no mention of orientation in evaluation section (rotation used only as training augmentation: 'data augmentation such [as] resizing, flipping, rotating, and minor translations') | Table I contains the quantitative results of binary cross-entropy (BCE) loss, accuracy, F1 score, precision and recall on the validation dataset of 49 images (5 % of our dataset). | we used it [watershedding] as a semi-automated approach to generate a dataset of masks that were used to train the neural network ... The parameters for this process were chosen manually and the results followed by close | arXiv:1912.01359v2 Sec III.B-D, Table I (published as Pontes-Filho et al., SAI IntelliSys 2021, Springer pp.549-558) |
| brainmage | no | independent | manual | Dice;HD95;sensitivity;specificity | the T1Gd scan of each patient was rigidly registered and resampled to an isotropic resolution of 1 mm 3 based on a common anatomical atlas, namely SRI | we used the large multi-institutional TCIA dataset for testing, thus applying the final models on a highly heterogeneous and previously unseen dataset | with manually-inspected and approved gold-standard segmentations | https://doi.org/10.1016/j.neuroimage.2020.117081 (PMC7597856) Sec. 2.1, 2.4, 2.6 |
| camri | no | independent | manual | Dice;Jaccard;PPV;sensitivity;Hausdorff | no mention of orientation in evaluation section (no orient/rotat/flip/position terms in full text) | leaving the remaining 20% of the rats as final performance testing dataset ... we tested our trained U-Net model on the Online dataset that was acquired from different scanners an[d]... | compared to manual drawing of brain masks by an anatomical expert according to the Paxinos and Watson rat atlas ... and Konsman mouse atlas | https://doi.org/10.3389/fnins.2020.568614 (PMC7575753) Methods: data split; evaluation metrics; Fig 2 |
| deepbet | no | independent | tool_derived | Dice | no mention of orientation in evaluation section; only training augmentation: "The standard image augmentations consist of four spatial transformations (flip, warp, rotate and zoom)" | The group cross-validation guarantees that all samples in the validation folds stem from datas | The ground truth masks are derived based on tissue segmentation masks generated by the CAT12 toolbox | https://doi.org/10.1016/j.compbiomed.2024.108845 (arXiv:2308.07003) Sec. 2.1-2.2, Results |
| deepbrain | not_reported | unclear | manual | Dice | README has no orientation information | "You can achieve **0.97 Dice metric** on the test set that is compound with a subset of entries from the" CC359/NFBS/ADNI; separation from training not stated | trained on a variety of manual-verified skull-stripping datasets | https://github.com/iitzco/deepbrain README |
| deepmri | not_reported | unclear | not_reported | Dice;sensitivity;specificity | Full text paywalled (ScienceDirect/Ovid); abstract does not mention orientation | Abstract only: "the proposed method at least matches state-of-the-art performance as demonstrated on three publicly available data sets: IBSR, LPBA40 and OASIS, totaling N=135 volumes." | Abstract does not describe reference-mask provenance | https://doi.org/10.1016/j.neuroimage.2016.01.024 abstract (Europe PMC / PubMed 26808333) |
| evac | no | independent | not_reported | Dice;Jaccard;Hausdorff | Each image was loaded to a common space of 1mm cube per voxel using the aﬃne matrix accompanied with the ﬁle. | For testing pur- poses, the LPBA40 dataset [53] and adult brains from the Ham- mers dataset [54, 55] were used. | Training: "1438 T1 MR images were used for training from the following public datasets"; provenance of LPBA40/Hammers test masks not described | arXiv:2206.02837v3 Sec. 3.4, Fig. 7, Table 1 |
| fastsurfer | no | independent | none | none | all MRI brain volumes are conformed to standard slice orientation and resolu | For this purpose we employ an independent testset consisting of 180 scans from ADNI | Brain mask not evaluated; mask derived from segmentation: "We use the full DKT brain volume segmentation to create a brainmask by closure" | https://doi.org/10.1016/j.neuroimage.2020.117012 (PMC7898243) Sec. 2.1, 2.3, 3.1 |
| fs_watershed | no | unclear | manual | Jaccard;Dice;miss_probability;false_detection_probability;risk_error_E(c) | no mention of orientation in evaluation section; validation data: "Validation data consisted of two data sets. All scans were MP-RAGES." | We build this atlas from a training set of accurately segmented brains (relationship of atlas training set to the 43 validation scans not stated) | we ran a study on 43 T1- weighted brain volumes that had also been manually skull stripped | https://doi.org/10.1016/j.neuroimage.2004.03.032 Validation / Risk evaluation section (author reprint nmr.mgh.harvard.edu/~fischl/reprints/Neuroimage_Segonne_watershed.pdf) |
| fsl_bet | no | no_training | manual | percent_error(volume non-intersection) | no mention of orientation in evaluation section; test data: "We used 45 MR images, taken from 15 different scanners (mostly 1.5 T and some 3 T, from 6 different manufacturers), using a wide range of slice thicknesses (0. | classical deformable-model method; no training data | quantitative evaluation against 45 gold‐standard hand segmentations | https://doi.org/10.1002/hbm.10062 (PMC6871816) Quantitative testing section; Fig. 16 |
| fsl_bet4animal | not_reported | no_training | none | none | No evaluation publication found for bet4animal. | Classical BET-derived deformable-surface tool; no training data. | No dedicated evaluation publication found; FSL documentation describes usage only. Original BET (Smith 2002) evaluated human data only. | FSL docs (bet4animal in FSL >=6.0.6; fsl.fmrib.ox.ac.uk/fsl/docs) ; Smith 2002 HBM doi:10.1002/hbm.10062 |
| hdbet | no | independent | manual | Dice;HD95 | First, all images were reoriented to the standard orientation (fslreorient2std | with the constraint that all patients from each of the 37 institution were either assigned to the training or test set | we generated a radiologist‐annotated GT reference brain mask for T1‐w sequences | https://doi.org/10.1002/hbm.24750 (PMC6865732) Methods 2.1-2.5 |
| mbe | no | independent | manual | Dice;HD95 | Each MRI was reoriented such that its image data were stored in a consistent right-anterior-superior orientation. | The remaining data that were not included in the training or validation datasets were used as the test dataset. | We generated a set of reference brain segmentations ... which uses a segmentation approach that we developed previously for human data (Shattuck et al., 2001), followed by manual editing and postprocessing. | https://doi.org/10.1101/2024.09.03.611106 v1 Sec 2.4-2.5.3, 2.7, Figs 3-4 |
| mindgrab | no | unclear | tool_derived | Dice;precision;recall;MSD;HD95 | no mention of orientation in evaluation section; test data resampled: "all data were resampled to 2563 shape with 1-mm isotropic resolution" | This included 131 label maps from the publicly available SynthStrip dataset (Hoopes et al., 2022); evaluation: "The validation dataset was derived from the multimodal benchmark compiled for SynthStrip evaluation" | All samples were accompanied by a silver standard (synthetically generated as an average of multiple automatically produced masks from different methods, but not human labels) | arXiv:2506.11860 Sec. 2.2-2.3, 3.1, Table 1, Suppl. Tables S1-S2 |
| munet | no | independent | manual | Dice;HD95;precision;recall | no mention of orientation in evaluation section (test data: 'MRI experimental parameters only differed in acquiring 19 0.7mm thick contiguous coronal slices') | we tested MU-Net trained on train and validation set on an independent test set that included 1782 MRI volumes from 817 mice. | Volumes within each study were manually segmented by an experienced rater, who had received a training and passed the qualification tests according to SOP | https://doi.org/10.1016/j.neuroimage.2021.117734 (author copy erepo.uef.fi) Sec 2.1.2, 2.5, 3.5 |
| nbest | not_reported | unclear | not_reported | not_reported | Full text inaccessible. README (not evaluation): "robust to: ... raw scans with or without any preprocessing: bias field correction, re-orientation, normalization, etc." | Abstract: "We extensively validated nBEST based on ... 1,469 scans with 11 species ... from 23 independent datasets." (train/test split not visible) | Not visible in abstract | https://doi.org/10.1016/j.neuroimage.2024.120652 (abstract, PMID 38797384); README github.com/TaoZhong11/nBEST |
| nhp | no | independent | manual | Dice;false-positive rate;false-negative rate | Sec 2.3: "we first re-conformed all T1w images into RPI orientation and applied a spatially adaptive non-local means filtering ... The preprocessed images were served as inputs for all the brain extraction approaches." | Fig 2: "Macaque Dataset I ... included 12 subjects from 6 sites to train the model. Another 30 subjects from these sites were used to evaluate versions of this model" | Sec 2.6: "evaluated the degree to which methods provided more similar brain masks as compared to the manually edited 'ground truth'. Specifically, we calculated Dice coefficients" | https://pmc.ncbi.nlm.nih.gov/articles/PMC8529630/ Sec 2.3, 2.5-2.6, Fig 2, Fig 4-5 |
| pigbet | not_reported | unclear | not_reported | Dice;IoU(Jaccard);HD | full text inaccessible; abstract: 'combined their predictions using majority voting. This ensemble strategy enhances robustness and reduces orientation-specific errors' (no rotated-test evaluation stated) | PigBET achieved high segmentation accuracy on the primary test set with a mean Dice coefficient of 0.981 ± 0.004 | abstract silent on reference-mask provenance | https://doi.org/10.1016/j.bosn.2025.07.001 abstract (via OpenAlex); repo README 'Orientation Helper' |
| preemacs | no | overlapping | manual | Dice;sensitivity;specificity | Sec 2.2.1: "it is necessary to reorient the image. This step generates an output volume in RAS space relative to the sphinx position" (masks evaluated after reorientation; orientation augmentation is training only) | Sec 4: "The PREEMACS brainmask tool was trained on 126 images from 18 PRIME-DE sites."; Results: "Fig. 2 A shows values of Dice, Sensitivity and Specificity for 126 masks obtained with PREEMACS brainmask tool." | Sec 2.2.1: "we built the brain masks using the atlasBREX pipeline and performed the corresponding manual correction ... the manually drawn reference mask was determined using three metrics: Dice coefficient" | https://doi.org/10.1016/j.neuroimage.2020.117671 (author PDF personal.inb.unam.mx/lconcha) Sec 2.2.1, 3.1, Fig 2, Sec 4 |
| pumba | not_reported | independent | not_reported | Dice;Jaccard;HD | Only training-time augmentation mentioned: "Random flips, translations and rotations are done as augmentation steps." No mention of orientation in the evaluation section. | "a strategy to train a model for brain extraction with no real brain images or labels." Test sets: "The datasets used for testing[...] can all be found online and be downloaded publicly, with the exception of the private | "In Fig. 3 we evaluate our method using TCGA [17, 18], MINDS [13] and LPBA40 [16] dataset." Provenance of reference masks (manual vs tool) not described; "Ground truth is not provided for the IXI dataset." | arXiv:2505.07159 (HTML v1), Methods/Results, Fig. 3 caption |
| robex | no | independent | manual | Dice;Jaccard;Hausdorff;MSD;HD95(surface distance) | no mention of orientation in evaluation section; test sets described as acquired: "ROBEX was compared with six other popular, publicly avail- able methods" | Abstract (PubMed): "Both models were trained using 92 scans from a proprietary dataset but they achieve a high degree of robustness on a variety of other datasets." | Manual delineations of the brain by an expert physiologist are available for all of them. [training set]; OASIS test masks: "The brain masks for this set were not manually delineated" | https://doi.org/10.1109/TMI.2011.2138152 Sec. II (datasets), Sec. IV metrics (author PDF pages.ucsd.edu/~ztu/publication/TMI11_ROBEX.pdf) |
| rs2net | not_reported | unclear | not_reported | Dice | full text inaccessible; abstract silent on orientation | we trained and evaluated the network using publicly available multi-center data, encompassing 1,037 rodents and 1,142 images from 89 centers, resulting in a preliminary mean Dice coefficient of 0.9914 | README: 'You can download the pre-trained model files and the annotated brain masks' (annotation provenance not stated in accessible text) | https://doi.org/10.1016/j.neuroimage.2024.120769 abstract (PubMed 39122056); github.com/VitoLin21/Rodent-Skull-Stripping README 'Data Description' |
| samson | no | no_training | manual | accuracy;Jaccard;Dice | no mention of orientation in evaluation section | SAM is a promptable image segmentation model that can generalise to tasks and data distributions beyond those encountered during training | The quality of the masks generated using the Full-Auto approach was evaluated through comparison with those extracted by an expert experimenter. | https://doi.org/10.1101/2024.03.07.583982 v1 Sec 2.3 Performance analysis; Fig 2-4 |
| sherm | no | no_training | manual | Jaccard;TPR(sensitivity);FPR | all images needed to be reoriented before processing to match the orientation of the template, which were done automatically using the header of NIfTI or DICOM files. | SHERM ... which only requires a brain template mask as the input | Manually drawn masks or the masks available from the atlases were used as the ‘ground truth’ to evaluate the accuracy of all methods. | https://doi.org/10.1007/s12021-020-09453-z (PMC7343626) Sec 2.1E, 2.3, Fig 4 |
| spmmouse | not_reported | no_training | none | none | No brain-extraction evaluation reported (abstract only) | Template/tissue-prior (SPM unified segmentation) method; no learned model is evaluated | The abstract reports a VBM genotype comparison only, with no brain-mask accuracy evaluation | https://doi.org/10.1016/j.nbd.2008.09.016 (abstract, PMID 18930824); SPMMouse repo (spmmouse.m, tpm/) |
| synthstrip | no | independent | manual | Dice;MSD;Hausdorff;volume_difference;sensitivity;specificity | no mention of orientation in evaluation section; rotation only in synthetic training: "Affine rotation 0–45 ∘" | We also include a subset of the infant T1w image dataset, using subjects held-out from training. | an “average” brain mask is computed for each subject by extracting the majority label value at every voxel. We refine the average masks manually | https://doi.org/10.1016/j.neuroimage.2022.119474 (arXiv:2203.09974v2) Sec. 3.4.2, Sec. 4.1, Tables 2-3, S1 |
