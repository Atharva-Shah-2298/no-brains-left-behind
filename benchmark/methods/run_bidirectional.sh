#!/bin/bash
# Wrapper for bidirectional (slug) = sidneyp/skull-stripper mouse fMRI 2D U-Net.
# Contract: run_bidirectional.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Produces a binary mask on the same grid as <in>. Exit 0 on success.
set -euo pipefail

IN="$1"
OUT="$2"
GPUFLAG=""
if [ "${3:-}" = "--gpu" ]; then
  GPUFLAG="--gpu"
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"
WEIGHTS="$M/weights/bidirectional/skull-stripper-paper.pth"
HUBDIR="$M/cache/torch/hub"
INFER="$M/methods/infer_bidirectional.py"

"$PY" "$INFER" "$IN" "$OUT" \
  --weights "$WEIGHTS" \
  --hub-dir "$HUBDIR" \
  --slice-axis 2 \
  $GPUFLAG
