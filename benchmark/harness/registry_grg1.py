"""Cross-species method registry for grg1 (PROTOCOL.md §4). Declared before any run.

Every method has a wrapper benchmark/methods_grg1/run_<name>.sh. Fields:
  gpu        run with --gpu in the sweep
  timeout    per-orientation wall-clock cap in seconds (PROTOCOL §5: <=10800 CPU, <=3600 GPU)
  role       specialist | generalist | human_baseline
  claimed    species the authors claim (in_domain); every other species is out_of_domain
  presets    species -> the per-species configuration the wrapper applies, taken from the
             method's own documentation (never tuned on test subjects)
  skip       species -> reason; ONLY physically impossible cells (skipped_by_design)
  env / container / weights / lockfile / version: provenance (provenance_grg1.py hashes them)
  runnable   False => infra_missing on grg1 (reason in `blocked`); see RUNNABILITY_GRG1.md

applicable(method, species) -> (run: bool, domain: str, reason: str).
Policy (Main, 2026-12-10): human_baseline tools and specialists run on ALL species, tagged
out_of_domain off their claimed species; only headline in-domain rankings filter by claim.
"""
from __future__ import annotations

SPECIES = ("human", "macaque", "marmoset", "rat", "mouse", "pig", "rabbit", "dog")
B = "/home/athshah/bex-grg1"
CE = "/home/athshah/miniconda3/envs"

# Small-FOV rescale preset shared by 1-mm-conforming human tools on animals: when the input's
# max FOV (shape x zooms) < 150 mm, voxel SPACING is inflated (header only) so the max FOV is
# 180 mm, the tool runs, and the original geometry is re-stamped on the mask (voxel grid 1:1).
# Inputs >= 150 mm and every BEX_SPECIES=human run are untouched (frozen human path).
FOV_RESCALE = "non-human & maxFOV<150mm: header-only zoom x(180/maxFOV), mask re-stamped 1:1"

REGISTRY: dict[str, dict] = {
    # ---------------- human tools (frozen human wrappers; non-human paths are inserted
    # blocks gated on BEX_SPECIES != human; human output proven identical to git HEAD) ------
    "fsl_bet": dict(gpu=False, timeout=600, role="human_baseline", claimed=("human",),
                    env="bex-fsl", lockfile="locks/bex-fsl.txt", version="FSL bet (bex-fsl)",
                    presets={"*": "bet -f 0.5 (no animal mode)"}),
    "bet2": dict(gpu=False, timeout=600, role="human_baseline", claimed=("human",),
                 env="bex-fsl", lockfile="locks/bex-fsl.txt", version="FSL bet2 (bex-fsl)"),
    "fs_watershed": dict(gpu=False, timeout=900, role="human_baseline", claimed=("human",),
                         env="FreeSurfer 8.1.0 native", version="mri_watershed (FS 8.1.0)"),
    "robex": dict(gpu=False, timeout=900, role="human_baseline", claimed=("human",),
                  env="ROBEX v1.2 linux64 binary", version="ROBEX 1.2",
                  weights=[f"{B}/bin/ROBEX/ROBEX", f"{B}/bin/ROBEX/ref_vols", f"{B}/bin/ROBEX/dat"],
                  presets={"*": "non-human: run native; on failure retry once with " + FOV_RESCALE}),
    "hdbet": dict(gpu=True, timeout=1200, role="human_baseline", claimed=("human",),
                  env="bex-hdbet", lockfile="locks/bex-hdbet.txt", version="HD_BET 2.0.1",
                  weights=["/home/athshah/hd-bet_params/release_2.0.0"],
                  presets={"*": "GPU with TTA, CPU --disable_tta (human wrapper convention)"}),
    "deepbet": dict(gpu=True, timeout=900, role="human_baseline", claimed=("human",),
                    env="bex-deepbet", lockfile="locks/bex-deepbet.txt", version="deepbet 1.0.2",
                    weights=[f"{CE}/bex-deepbet/lib/python3.11/site-packages/data/models/model.pt",
                             f"{CE}/bex-deepbet/lib/python3.11/site-packages/data/models/bbox_model.pt"]),
    "evac": dict(gpu=False, timeout=900, role="human_baseline", claimed=("human",),
                 env="bex-evac", lockfile="locks/bex-evac.txt", version="dipy 1.12.1 EVACPlus",
                 weights=["/home/athshah/.dipy/evac/evac_default_weights.h5"]),
    "synthstrip": dict(gpu=True, timeout=900, role="human_baseline", claimed=("human",),
                       env="bex-synthstrip", lockfile="locks/bex-synthstrip.txt",
                       version="nipreps.synthstrip + FreeSurfer synthstrip.1.pt",
                       weights=["/usr/local/freesurfer/8.1.0/models/synthstrip.1.pt"],
                       presets={"*": FOV_RESCALE}),
    # MindGrab = brainchop `--skull-strip` (== --model mindgrab). `brainchop` is the alias used
    # by the human raw CSVs. --no-optimize only skips the interactive BEAM=2 first-run prompt
    # (masks identical with/without, and with --beam 2: 0 differing voxels on the human smoke);
    # --border left at its default 0. tinygrad's NV backend ignores CUDA_VISIBLE_DEVICES, so the
    # human path always uses the GPU; the non-human CPU path uses DEV=CPU with envs/clang.
    "mindgrab": dict(gpu=True, timeout=900, role="human_baseline", claimed=("human",),
                     env="bex-brainchop (+ envs/clang for the non-human CPU path)",
                     lockfile="locks/bex-brainchop.txt", version="brainchop 0.2.5, tinygrad 0.13.0",
                     weights=["/home/athshah/.cache/brainchop/models/mindgrab/model.json",
                              "/home/athshah/.cache/brainchop/models/mindgrab/model.pth"],
                     presets={"*": FOV_RESCALE + "; --no-optimize (no mask effect), --border 0"}),
    "pumba": dict(gpu=False, timeout=900, role="generalist", claimed=SPECIES,
                  env="bex-pumba", lockfile="locks/bex-pumba.txt",
                  weights=[f"{B}/repos/PUMBA/torch_weights.pt"],
                  presets={"human": "transform_img (frozen human path)",
                           "*": "resize (README: 'resize is more stable'; transform_img for human)"}),
    "fastsurfer": dict(gpu=True, timeout=1800, role="human_baseline", claimed=("human",),
                       env="bex-fastsurfer", lockfile="locks/bex-fastsurfer.txt",
                       version="FastSurfer v2.6.1 (6fa0b02) FastSurferCNN/VINN seg -> mri/mask.mgz",
                       weights=[f"{B}/weights/fastsurfer"],
                       presets={"*": "run_prediction defaults (--vox_size min, --image_size auto); "
                                     "empty-label assertion -> empty mask"}),
    "brainmage": dict(gpu=True, timeout=1800, role="human_baseline", claimed=("human",),
                      env="bex-fastsurfer (reused)", version="CBICA/BrainMaGe 2c8395b resunet_ma",
                      weights=[f"{B}/weights/brainmage/resunet_ma.pt"],
                      presets={"*": "input reoriented (header, exact) to LPS = SRI-24 training "
                                    "voxel order; no atlas registration"}),
    "antspynet_human": dict(gpu=False, timeout=1800, role="human_baseline", claimed=("human",),
                            env="envs/bex-antspynet (CPU-only TF)", lockfile="locks/bex-antspynet.txt",
                            version="antspynet 0.3.2, antspyx 0.6.3, tensorflow 2.22.0",
                            weights=[f"{B}/weights/antspynet/brainExtractionRobustT1.h5",
                                     f"{B}/weights/antspynet/brainExtractionRobustT2.h5",
                                     f"{B}/weights/antspynet/S_template3.nii.gz"],
                            presets={"marmoset": "t2", "rat": "t2", "mouse": "t2", "*": "t1"}),
    "deepbrain": dict(gpu=False, timeout=600, role="human_baseline", claimed=("human",),
                      env="envs/bex-tf1 (py3.7, tensorflow-cpu 1.15.0)", lockfile="locks/bex-tf1.txt",
                      version="iitzco/deepbrain dbeff0e Extractor, threshold 0.5",
                      weights=[f"{B}/repos/deepbrain/deepbrain/models/graph_v2.pb"]),
    "deepmri": dict(gpu=False, timeout=10800, role="human_baseline", claimed=("human",),
                    env="envs/bex-deepmri (py2.7, Theano 1.0.4, CPU)", lockfile="locks/bex-deepmri.txt",
                    version="GUR9000/Deep_MRI_brain_extraction 714dac1 deep3Dpredict defaults",
                    weights=[f"{B}/repos/Deep_MRI_brain_extraction/OASIS_ISBR_LPBA40__trained_CNN.save"]),
    # ---------------- NHP deep learning ---------------------------------------------------
    "nbest": dict(gpu=True, timeout=1800, role="specialist",
                  claimed=("macaque", "marmoset"),
                  container=f"{B}/containers/nbest_1.3.sif",
                  container_source="docker://wxyabc/nbest:1.3 sha256:a1c2268493d1da4d25c81aefe0426c2610a1d49c49d604467192751ff3407e7b",
                  lockfile="locks/nbest_1.3.sif.txt",
                  version="nBEST 1.3 (nnU-Net 1.6.6 fork) Task509 model_be fold 1, LCC",
                  presets={"*": "single continual-learning model_be (no species switch)"}),
    "nhp": dict(gpu=True, timeout=900, role="specialist", claimed=("macaque", "pig"),
                env="bex-hdbet (reused)", lockfile="locks/bex-hdbet.txt",
                version="HumanBrainED/NHP-BrainExtraction 975baef predict_volumes",
                weights=[f"{B}/repos/NHP-BrainExtraction/UNet_Model/models"],
                presets={"pig": "Site-All-T-epoch_36_update_with_Site_Pigs_09.model (README pig model)",
                         "human": "Site-Human-epoch_08.model",
                         "*": "Site-All-T-epoch_36_update_with_Site_6_plus_7-epoch_09.model (macaque release)"}),
    "preemacs": dict(gpu=False, timeout=600, role="specialist", claimed=("macaque",),
                     env="envs/bex-tf2 (tensorflow-cpu 2.15.1)", lockfile="locks/bex-tf2.txt",
                     version="pGarciaS/PREEMACS c57835c monkey_deepbrain graph.pb, threshold 0.5",
                     weights=[f"{B}/repos/PREEMACS/monkey_deepbrain/deepbrain/models/graph.pb"],
                     presets={"*": "CNN only; interactive M1 preprocessing (fslview QC) not run"}),
    # ---------------- rodent / multi-species deep learning --------------------------------
    "rs2net": dict(gpu=True, timeout=3600, role="specialist", claimed=("rat", "mouse"),
                   env="envs/bex-rodent-torch", lockfile="locks/bex-rodent-torch.txt",
                   version="VitoLin21/Rodent-Skull-Stripping 937e778 (nnU-Net + RSSNet)",
                   weights=[f"{B}/weights/rs2net/RS2_pretrained_model.pt"],
                   presets={"*": "single model; tool resamples to 0.25x0.2x0.16 mm"}),
    "camri": dict(gpu=True, timeout=3600, role="specialist", claimed=("rat",),
                  env="envs/bex-rodent-tf", lockfile="locks/bex-rodent-tf.txt",
                  version="CAMRIatUNC RodentMRISkullStripping dfa1a12 rat_brain-2d_unet",
                  weights=[f"{B}/repos/RodentMRISkullStripping/rbm/scripts/rat_brain-2d_unet.hdf5"],
                  presets={"rat": "-s 0.1 (rbm documented default for rats), input reoriented to RIA",
                           "*": "-s 0.1*(V/2.3 mL)^(1/3) with fixed textbook brain volumes "
                                "(harness rule, NOT documented by the tool; declared a priori), "
                                "in-plane grid >= 160 vox, RIA"}),
    "samson": dict(gpu=True, timeout=3600, role="specialist", claimed=("rat", "mouse"),
                   env="envs/bex-rodent-torch", lockfile="locks/bex-rodent-torch.txt",
                   version="CanalsLab/SAMson 4cda677 Full-Auto (samson-mri 1.0.0)",
                   weights=[f"{B}/weights/samson/sam_vit_h_4b8939.pth"],
                   presets={"*": "Full-Auto, --orientation from header, template range [4,33] "
                                 "(package whole-brain default)"}),
    "bidirectional": dict(gpu=True, timeout=900, role="specialist", claimed=("mouse",),
                          env="envs/bex-rodent-torch", lockfile="locks/bex-rodent-torch.txt",
                          version="sidneyp/skull-stripper 35e6bb5 (Pontes-Filho 2021)",
                          weights=[f"{B}/repos/skull-stripper/paper_weights/skull-stripper-paper.pth"],
                          presets={"*": "reorient to RSP, 2D slices on axis 3"}),
    "mbe": dict(gpu=True, timeout=2400, role="specialist", claimed=("mouse",),
                env="envs/bex-rodent-torch", lockfile="locks/bex-rodent-torch.txt",
                version="MouseSuite MBE 5d67d62 (SwinUNETR)",
                weights=[f"{B}/weights/mbe/MBE_weights/invivo_iso/checkpoint_best.pth",
                         f"{B}/weights/mbe/MBE_weights/invivo_aniso/checkpoint_best.pth"],
                presets={"*": "max/min voxel size > 3 -> invivo_aniso -d 2 --patch_size 128, "
                              "else invivo_iso (README); RAS; --pp"}),
    "munet": dict(gpu=True, timeout=1800, role="specialist", claimed=("mouse",),
                  env="envs/bex-rodent-torch", lockfile="locks/bex-rodent-torch.txt",
                  version="Hierakonpolis/MU-Net ab949d2 multinet",
                  weights=[f"{B}/repos/MU-Net/weights", f"{B}/repos/MU-Net/AuxW"],
                  presets={"*": "README defaults (multinet, bbox on, N3 off), RIA; if the bbox net "
                                "finds nothing rerun with documented --boundingbox False"}),
    "ben": dict(gpu=True, timeout=900, role="generalist",
                claimed=("mouse", "rat", "marmoset", "macaque", "human"),
                env="envs/bex-rodent-tf", lockfile="locks/bex-rodent-tf.txt",
                version="yu02019/BEN e2fe902",
                weights=[f"{B}/weights/ben"],
                presets={"rat": "Rat-T2WI-94T-CAMRI, check RIA", "mouse": "Mouse_T2WI_7T, RIA",
                         "marmoset": "Marmoset_T2WI_94T, RPI", "macaque": "Macaque-T1WI, RPI",
                         "human": "Human_UKB_tune, RPI",
                         "rabbit": "closest-species fallback Rat-T2WI-94T-CAMRI, RIA (weight README)",
                         "pig": "closest-species fallback Macaque-T1WI, RPI",
                         "dog": "closest-species fallback Macaque-T1WI, RPI"}),
    # ---------------- classical animal / rodent -----------------------------------------
    "afni_3dskullstrip": dict(gpu=False, timeout=3600, role="generalist",
                              claimed=("human", "macaque", "marmoset", "rat"),
                              env="AFNI 26.3.16 linux_rocky_8 + afni_libs (libGLw/libXm debs)",
                              lockfile="locks/afni_rocky8.txt",
                              presets={"human": "default", "rat": "-rat", "macaque": "-monkey",
                                       "marmoset": "-marmoset",
                                       "mouse": "-rat (closest-size rule)", "rabbit": "-marmoset (closest-size rule)",
                                       "pig": "-monkey (closest-size rule)", "dog": "-monkey (closest-size rule)"}),
    "fsl_bet4animal": dict(gpu=False, timeout=1800, role="generalist",
                           claimed=("human", "macaque", "marmoset", "rat", "mouse", "pig"),
                           env="bex-fsl", lockfile="locks/bex-fsl.txt",
                           presets={"human": "-z 0 -R", "macaque": "-z 2 -R", "marmoset": "-z 3",
                                    "rat": "-z 5", "mouse": "-z 6", "pig": "-z 7 -R (mini pig)",
                                    "rabbit": "-z 4 -R (night monkey, closest-size rule)",
                                    "dog": "-z 2 -R (macaque, closest-size rule)"}),
    "aidamri": dict(gpu=False, timeout=3600, role="specialist", claimed=("rat", "mouse"),
                    env="envs/aidamri + bex-fsl bet", lockfile="locks/aidamri.txt",
                    version="aswendtlab/AIDAmri preProcessing_T2 defaults",
                    presets={"*": "LIP reorient, MICO bias (seed 0), applyBET frac 0.15 radius 45 -R "
                                  "(single rodent parameter set)"}),
    "sherm": dict(gpu=False, timeout=10800, role="specialist", claimed=("rat", "mouse"),
                  env="envs/octave (GNU Octave 10.3) + VLFeat mex + NIfTI_tools", lockfile="locks/octave.txt",
                  version="liu-yikang/SHERM-rodentSkullStrip c44afe8 (unmodified 0.85 gate)",
                  weights=[f"{B}/repos/SHERM/rodent_brain_polar_descriptor.mat"],
                  presets={"mouse": "animal=mouse", "*": "animal=rat (rat for every non-mouse species)",
                           "all": "N3 (mri_nu_correct.mni --n 4) first, as the upstream test data"}),
    "spmmouse": dict(gpu=False, timeout=10800, role="specialist", claimed=("mouse",),
                     env="envs/octave + SPM8 r6313 (Octave mex rebuild)", lockfile="locks/octave.txt",
                     version="SPMMouse (neurospin/spmmouse mirror) mouse-C57 preset",
                     weights=[f"{B}/repos/spmmouse/mouse-C57.mat", f"{B}/repos/spmmouse/tpm"],
                     presets={"*": "mouse-C57 preset, origin at volume centre, c1+c2+c3 > 0.5"}),
    # ---------------- registration / template methods -----------------------------------
    "ants": dict(gpu=False, timeout=10800, role="generalist",
                 claimed=("human", "macaque", "marmoset", "rat", "mouse", "rabbit", "dog"),
                 env="bex-ants", lockfile="locks/bex-ants.txt", version="ANTs 2.6.5.dev1",
                 weights=[f"{B}/weights/ants_template/MICCAI2012-Multi-Atlas-Challenge-Data",
                          f"{B}/weights/templates"],
                 presets={"human": "MICCAI2012 OASIS T_template0 + prob/reg masks (frozen path)",
                          "macaque": "NMT v2.0 sym head/brainmask, -c 3x1x2x3 (T1)",
                          "dog": "Datta 2012 in-vivo head T1, -c 3x1x2x3",
                          "rabbit": "RBT v1.0 T1 head, -c 3x1x2x3",
                          "marmoset": "MBM v3 largeFOV head, -c 3x3x2x1 (T2)",
                          "rat": "SIGMA v2.0 in-vivo head (0..1000), -c 3x3x2x1",
                          "mouse": "ANTsXNet B-spline T2w head, -c 3x3x2x1"},
                 skip={"pig": "antsBrainExtraction needs a whole-head (skull-on) template; "
                              "no downloadable whole-head pig template exists (Benn 2020, "
                              "Saikali, Conrad, Illinois are brain-only)"}),
    "animalwarper": dict(gpu=False, timeout=10800, role="specialist",
                         claimed=("macaque", "marmoset", "rat"),
                         env="AFNI 26.3.16 linux_rocky_8 + afni_libs", lockfile="locks/afni_rocky8.txt",
                         weights=[f"{B}/weights/templates"],
                         presets={"*": "@animal_warper -base <species brain template> -skullstrip "
                                       "<species brainmask>, -feature_size 0.5",
                                  "mouse": "-feature_size 0.1",
                                  "pig": "brain-only Benn 2020 base (help: -base NMT_*_SS)"}),
    "atlasbrex": dict(gpu=False, timeout=10800, role="specialist",
                      claimed=("macaque", "marmoset", "mouse"),
                      env="envs/bex-atlasbrex (FSL fnirt/flirt/fugue/avwutils)",
                      lockfile="locks/bex-atlasbrex.txt", version="atlasBREX afb76b8",
                      weights=[f"{B}/weights/templates"],
                      presets={"*": "README example -reg 1 -w 10,10,10 -f 0.2 -msk b,0.5,0,0; "
                                    "-vox 1 for non-human"},
                      skip={"pig": "atlasBREX needs a whole-head template (-nb); none exists for pig"}),
    "antspynet": dict(gpu=False, timeout=1800, role="specialist", claimed=("mouse",),
                      env="envs/bex-antspynet (CPU-only TF)", lockfile="locks/bex-antspynet.txt",
                      version="antspynet 0.3.2 mouse_brain_extraction(modality='t2')",
                      weights=[f"{B}/weights/antspynet/mouseT2wBrainExtraction3D.h5",
                               f"{B}/weights/antspynet/bsplineT2MouseTemplate.nii.gz",
                               f"{B}/weights/antspynet/bsplineT2MouseTemplateBrainMask.nii.gz"]),
    "antsxmouse": dict(gpu=False, timeout=1800, role="specialist", claimed=("mouse",),
                       env="envs/bex-antspynet (CPU-only TF)", lockfile="locks/bex-antspynet.txt",
                       version="ANTsXMouseBrainMapping README pipeline: N4 then mouse_brain_extraction",
                       weights=[f"{B}/weights/antspynet/mouseT2wBrainExtraction3D.h5"],
                       presets={"*": "N4 (shrink 2, 4x50 it, spline 20) then t2 network"}),
    "pigbet": dict(gpu=True, timeout=3600, role="specialist", claimed=("pig",),
                   env="envs/pigbet + envs/fsl-fast", lockfile="locks/pigbet.txt",
                   version="PigBET 4a188e6 (smp 0.3.3, efficientnet_pytorch 0.7.1, timm 0.9.2)",
                   weights=[f"{B}/weights/pigbet"],
                   presets={"*": "fast -B bias-restored input; exact header reorient to IAL; "
                                 "threshold 0.5, 2-of-3 view vote"}),
}
ALIASES = {"brainchop": "mindgrab"}


def applicable(method: str, species: str) -> tuple[bool, str, str]:
    e = REGISTRY[ALIASES.get(method, method)]
    if species in e.get("skip", {}):
        return False, "skipped_by_design", e["skip"][species]
    domain = "in_domain" if species in e.get("claimed", ()) else "out_of_domain"
    return True, domain, ""


def preset(method: str, species: str) -> str:
    return REGISTRY[ALIASES.get(method, method)].get("presets", {}).get(species, "")
