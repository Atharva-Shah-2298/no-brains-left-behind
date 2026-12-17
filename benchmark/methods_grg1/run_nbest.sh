#!/bin/bash
# nBEST (Zhong et al. 2024 NeuroImage; github.com/TaoZhong11/nBEST) brain-extraction step only.
# Official Docker image wxyabc/nbest:1.3 run through Singularity. nBEST ships ONE lifelong/continual-
# learning brain-extraction model (Task509 fold_1 model_be, nnU-Net v1 fork, trainer
# nnUNetTrainerV2_DA3_BN_UNeXt_axial_attn) covering all NHP species it was trained on (macaque,
# marmoset, chimpanzee, ...); there is no species switch, so every species gets the same model.
# Post-processing as in the image's nBEST.py: keep the largest connected component.
# Usage: run_nbest.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
SIF="$BEXM/containers/nbest_1.3.sif"
bex_need "$SIF" "$IN"
G=no; DEV=cpu
if [ "${3:-}" = "--gpu" ]; then G=yes; DEV=cuda
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
else export CUDA_VISIBLE_DEVICES="" SINGULARITYENV_CUDA_VISIBLE_DEVICES=""; fi
export SINGULARITYENV_MPLCONFIGDIR=/tmp SINGULARITYENV_MKL_THREADING_LAYER=GNU SINGULARITYENV_MKL_SERVICE_FORCE_INTEL=1
TMP="$(mktemp -d /tmp/nbest_XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/job/data" "$TMP/job/brain_mask"
# The trainer loads '../nnUNet_preprocessed/Task509_tissue_infant/nnUNetPlansv2.1_plans_3D.pkl'
# relative to the cwd (upstream runs from /workspace/demo); point that path at the image's copy.
ln -s /workspace/nnUNet_preprocessed "$TMP/nnUNet_preprocessed"
# nnU-Net v1 input naming <case>_0000.nii.gz; this fork writes the prediction under the same name
cp "$IN" "$TMP/job/data/case_0000.nii.gz"
bex_prov nbest "$DEV" image=wxyabc/nbest:1.3@sha256:a1c2268493d1da4d25c81aefe0426c2610a1d49c49d604467192751ff3407e7b model=Task509/fold_1/model_be
# The continual-learning trainer writes a small *_trained_on.pkl under a path baked into its plans
# (/home/ubuntu/nnUNeXt/...), which Docker (root, writable rootfs) allows: bind a scratch dir there.
mkdir -p "$TMP/ubuntu"
NV=""; [ "$G" = yes ] && NV="--nv"
singularity exec $NV --cleanenv --containall --no-home -B /tmp -B "$BEXM" -B "$TMP/ubuntu:/home/ubuntu" "$SIF" bash -c "cd '$TMP/job' && nnUNet_predict -i data/ -o brain_mask/ -t 509 -m 3d_fullres \
  -chk model_be -tr nnUNetTrainerV2_DA3_BN_UNeXt_axial_attn -f 1 -p nnUNetPlans_pretrained_IDENTIFIER" >&2
RAW="$(ls "$TMP"/job/brain_mask/case*.nii.gz 2>/dev/null | head -1 || true)"
[ -n "$RAW" ] || { ls -la "$TMP/job/brain_mask" >&2; echo "nnUNet_predict produced no mask" >&2; exit 1; }
bex_finalize "$RAW" "$IN" "$OUT" --thr 0.5 --lcc
