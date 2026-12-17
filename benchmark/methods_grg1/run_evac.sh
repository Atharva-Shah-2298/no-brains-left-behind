#!/bin/bash
# EVAC+ (dipy, DL) -> binary brain mask (input grid).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"; PY="$(bex_pyenv bex-evac)"
[ "${3:-}" = "--gpu" ] || export CUDA_VISIBLE_DEVICES=""
if [ "$BEX_SPECIES" != human ]; then
  # Cross-species only (human path below is unchanged): same EVAC+ call (EVACPlus() defaults, as
  # in the human path), but an empty prediction is written as an empty mask (exit 0), not a crash.
  bex_prov evac "$([ "${3:-}" = "--gpu" ] && echo cuda || echo cpu)"
  TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
  "$PY" - "$IN" "$TMP/mask.nii.gz" <<'PY'
import sys, numpy as np, nibabel as nb
from dipy.nn.evac import EVACPlus
from dipy.io.image import load_nifti
inp,out=sys.argv[1:3]
data, affine = load_nifti(inp)
mask = EVACPlus().predict(data.astype("float32"), affine)
nb.Nifti1Image((np.asarray(mask)>0.5).astype("uint8"), nb.load(inp).affine).to_filename(out)
PY
  bex_finalize "$TMP/mask.nii.gz" "$IN" "$OUT"
  exit 0
fi
"$PY" - "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
from dipy.nn.evac import EVACPlus
from dipy.io.image import load_nifti
inp,out=sys.argv[1:3]
data, affine = load_nifti(inp)
mask = EVACPlus().predict(data.astype("float32"), affine)
r=nb.load(inp); h=r.header.copy(); h.set_data_dtype("uint8")
nb.Nifti1Image((np.asarray(mask)>0.5).astype("uint8"), r.affine, h).to_filename(out)
assert (np.asarray(mask)>0.5).sum()>0,"empty"; print("evac vox",int((np.asarray(mask)>0.5).sum()))
PY
