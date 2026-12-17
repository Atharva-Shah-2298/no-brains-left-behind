#!/bin/bash
# FSL BET -> binary brain mask (input grid). Usage: run_fsl_bet.sh <in> <out> [--gpu] 
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"; bex_fsl
IN="$1"; OUT="$2"; FRAC="${BEX_BET_FRAC:-0.5}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
bet "$IN" "$TMP/b" -m -n -f "$FRAC"
fslmaths "$TMP/b_mask" -bin "$OUT" -odt char
