#!/bin/bash
# HD-BET (DL, nnU-Net) -> binary brain mask (input grid). GPU by default.
# Usage: run_hdbet.sh <in> <out> [--gpu]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"; PY="$(bex_pyenv bex-hdbet)"; HDBET=/home/athshah/miniconda3/envs/bex-hdbet/bin/hd-bet
DEV="cpu"; TTA="--disable_tta"; [ "${3:-}" = "--gpu" ] && { DEV="cuda"; TTA=""; } || export CUDA_VISIBLE_DEVICES=""
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
"$HDBET" -i "$IN" -o "$W/out.nii.gz" -device "$DEV" --save_bet_mask --no_bet_image $TTA >/dev/null 2>&1
M="$W/out_bet.nii.gz"; [ -f "$M" ] || { echo "no mask at $M" >&2; exit 1; }
# Cross-species only (human path unchanged): empty prediction -> empty mask, exit 0.
if [ "$BEX_SPECIES" != human ]; then bex_prov hdbet "$DEV" tta="$([ -n "$TTA" ] && echo off || echo on)"; bex_finalize "$M" "$IN" "$OUT"; exit 0; fi
"$PY" - "$M" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("hdbet vox",int(d.sum()))
PY
