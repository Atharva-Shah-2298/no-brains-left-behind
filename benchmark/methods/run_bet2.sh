#!/bin/bash
# FSL-BET2 (BET2-style, robust brain centre) -> binary brain mask.
# Usage: run_bet2.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Uses `bet ... -R` which iteratively estimates a robust brain centre and runs the
# BET2 surface model. Reorients to standard space, then resamples the mask back onto
# the ORIGINAL input grid/orientation so output matches input exactly, then binarizes.
set -euo pipefail
IN="$1"; OUT="$2"
FRAC="${BEX_BET_FRAC:-0.5}"

module load fsl/6.0.7.18 >/dev/null 2>&1 || true

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# Reorient to standard space (helps BET2 centre estimation).
fslreorient2std "$IN" "$TMP/in_std" || cp "$IN" "$TMP/in_std.nii.gz"

# BET2-style: -R robust brain-centre estimation, -m produce mask, -n skip brain image, -f fractional threshold.
bet "$TMP/in_std" "$TMP/b" -R -m -n -f "$FRAC"

# Resample mask back onto ORIGINAL input grid with nearest-neighbour, then binarize.
flirt -in "$TMP/b_mask" -ref "$IN" -applyxfm -usesqform -interp nearestneighbour -out "$TMP/mask_orig"
fslmaths "$TMP/mask_orig" -bin "$OUT" -odt char
