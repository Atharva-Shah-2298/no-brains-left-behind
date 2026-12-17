#!/bin/bash
# deepbet (DL, human-trained) -> binary brain mask (input grid). GPU by default.
# Usage: run_deepbet.sh <in> <out> [--gpu]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"; PY="$(bex_pyenv bex-deepbet)"
NO_GPU="True"; [ "${3:-}" = "--gpu" ] && NO_GPU="False" || export CUDA_VISIBLE_DEVICES=""
TMP="$(mktemp --suffix=.nii.gz)"; trap 'rm -f "$TMP"' EXIT
"$PY" - "$IN" "$TMP" "$NO_GPU" <<'PY'
import sys
from deepbet import run_bet
run_bet(input_paths=[sys.argv[1]], mask_paths=[sys.argv[2]], no_gpu=(sys.argv[3]=="True"), skip_broken=False)
PY
# Cross-species only (human path unchanged): empty prediction -> empty mask, exit 0.
if [ "$BEX_SPECIES" != human ]; then bex_prov deepbet "$([ "$NO_GPU" = False ] && echo cuda || echo cpu)"; bex_finalize "$TMP" "$IN" "$OUT"; exit 0; fi
"$PY" - "$TMP" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("deepbet vox",int(d.sum()))
PY
