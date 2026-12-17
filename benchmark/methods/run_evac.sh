#!/usr/bin/env bash
# Trimmed OOD (fast-skip): DL model hangs on the large pig volume (256x288x288),
# burning the per-orientation timeout. Keep rat/rabbit/dog. Recorded as not-applicable.
case "${BEX_SPECIES:-}" in pig) echo "not applicable: hangs on large pig volume (trimmed)" >&2; exit 3;; esac
# EVAC+ brain extraction wrapper (family: DL; dipy.nn.evac.EVACPlus).
#
# Usage: run_evac.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
#
# Writes a binary (0/1) brain mask NIfTI in the same grid/orientation as the
# input and exits 0 on success. The EVAC+ model is human-trained (Park et al.
# 2022); non-human species will execute but Dice may be poor.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: run_evac.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
GPU_FLAG=""
if [ "${3:-}" = "--gpu" ]; then
    GPU_FLAG="--gpu"
else
    export CUDA_VISIBLE_DEVICES=""
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"

# Use the pre-fetched weights cache (populated in $M/weights/evac). dipy looks
# in $DIPY_HOME/evac; point it at a location that already holds the weights so
# no network access is needed at run time.
if [ -f "$M/weights/evac/evac_weights.pth" ]; then
    export DIPY_HOME="$M/weights"
fi

"$PY" "$M/methods/evac_infer.py" "$IN" "$OUT" $GPU_FLAG
