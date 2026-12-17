#!/usr/bin/env bash
# BEN (Brain Extraction Net) wrapper.
# Usage: run_ben.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as the input.
# Method: legacy TensorFlow/Keras BEN run under an isolated venv (Keras 3 / TF 2.21)
# built off bex-tf. Weights: macaque T1WI pretrained checkpoint.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
GPU="no"
if [ "${3:-}" = "--gpu" ]; then
    GPU="yes"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
PY="$M/envs/venvs/ben/bin/python"
REPO="$M/envs/repos/BEN"
DRIVER="$M/methods/ben_infer_single.py"

# BEN ships per-species checkpoints; pick the one matching this species (and its
# modality). BEN has no pig/rabbit/dog checkpoint, so it is not applicable there.
case "${BEX_SPECIES:-macaque}" in
  rat)      WDIR="Rat-T2WI-94T-CAMRI_epoch20__06230958" ;;  # matches CAMRI T2w rat
  macaque)  WDIR="Macaque-T1WI-76_03222044" ;;
  mouse)    WDIR="Mouse_T2WI_7T_2022_07191047" ;;
  marmoset) WDIR="Marmoset_T2WI_94T_2022_07191203" ;;
  *) echo "BEN: no species-appropriate checkpoint for '${BEX_SPECIES:-unknown}'; not applicable." >&2; exit 3 ;;
esac
WEIGHT="${BEN_WEIGHT:-$M/weights/BEN/$WDIR/.hdf5}"

if [ "$GPU" = "no" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi
export TF_CPP_MIN_LOG_LEVEL=3

# NHP orientation check improves cross-species robustness for macaque.
"$PY" "$DRIVER" \
    --input "$IN" \
    --output "$OUT" \
    --weight "$WEIGHT" \
    --repo "$REPO" \
    --check RPI

if [ ! -s "$OUT" ]; then
    echo "ERROR: output mask not created: $OUT" >&2
    exit 1
fi

echo "BEN done: $OUT"
