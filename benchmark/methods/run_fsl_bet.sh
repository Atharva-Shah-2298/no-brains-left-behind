#!/bin/bash
# FSL BET -> binary brain mask. Usage: run_fsl_bet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu] [-f FRAC]
set -euo pipefail
IN="$1"; OUT="$2"; FRAC="${BEX_BET_FRAC:-0.5}"
module load fsl/6.0.7.18 >/dev/null 2>&1 || true
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
bet "$IN" "$TMP/b" -m -n -f "$FRAC"
fslmaths "$TMP/b_mask" -bin "$OUT"
