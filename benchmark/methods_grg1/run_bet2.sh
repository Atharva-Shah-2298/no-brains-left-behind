#!/bin/bash
# FSL BET2 (robust brain-centre, -R) -> binary brain mask (input grid). No reorient
# (conda FSL lacks MNI standard data; -R works directly on the native grid).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"; bex_fsl
IN="$1"; OUT="$2"; FRAC="${BEX_BET_FRAC:-0.5}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
bet "$IN" "$TMP/b" -R -m -n -f "$FRAC"
fslmaths "$TMP/b_mask" -bin "$OUT" -odt char
