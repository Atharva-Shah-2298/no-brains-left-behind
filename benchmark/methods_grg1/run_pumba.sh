#!/bin/bash
# PUMBA (FM, purely-synthetic multimodal/multispecies) -> binary brain mask (input grid).
# Bundled torch weights; small 128^3 net (runs fast on CPU). Usage: run_pumba.sh <in> <out> [--gpu]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$(readlink -f "$1")"; OUT="$(readlink -f "$2")"; PY="$(bex_pyenv bex-pumba)"; REPO="$BEXM/repos/PUMBA"
export CUDA_VISIBLE_DEVICES=""
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ "$BEX_SPECIES" != human ]; then
  # Cross-species only (human path below is unchanged). PUMBA README: "`resize` is more stable,
  # but `transform_img` calculates using an isotropic image, which are often beneficial with human
  # images" -> the documented non-human preset is `resize`. Empty masks are written (exit 0).
  bex_prov pumba cpu transform=resize
  ( cd "$REPO" && "$PY" pumba_testing_torch.py "$IN" "$TMP/pumba.nii.gz" resize >&2 )
  bex_finalize "$TMP/pumba.nii.gz" "$IN" "$OUT"
  exit 0
fi
( cd "$REPO" && "$PY" pumba_testing_torch.py "$IN" "$TMP/pumba.nii.gz" transform_img >/dev/null 2>&1 )
"$PY" - "$TMP/pumba.nii.gz" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
m,ref,out=sys.argv[1:4]; d=(np.asanyarray(nb.load(m).dataobj)>0.5).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8"); nb.Nifti1Image(d,r.affine,h).to_filename(out)
assert d.sum()>0,"empty"; print("pumba vox",int(d.sum()))
PY
