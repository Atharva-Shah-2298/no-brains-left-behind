#!/bin/bash
# FreeSurfer Hybrid Watershed (mri_watershed) -> binary brain mask (input grid). CPU.
# Usage: run_fs_watershed.sh <in.nii.gz> <out_mask.nii.gz> [--gpu(ignored)]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
# -brainmask writes the skull-stripped brain volume; mask = brain>0.
mri_watershed "$IN" "$TMP/brain.mgz"
# Cross-species only (human path unchanged): empty prediction -> empty mask, exit 0.
if [ "$BEX_SPECIES" != human ]; then bex_prov fs_watershed cpu; bex_finalize "$TMP/brain.mgz" "$IN" "$OUT" --thr 0; exit 0; fi
"$(bex_pyenv bex-harness)" - "$TMP/brain.mgz" "$IN" "$OUT" <<'PY'
import sys, numpy as np, nibabel as nb
b, ref, out = sys.argv[1:4]
bd=np.asanyarray(nb.load(b).dataobj); d=(bd>0).astype("uint8"); r=nb.load(ref)
h=r.header.copy(); h.set_data_dtype("uint8")
nb.Nifti1Image(d, r.affine, h).to_filename(out)
assert d.sum()>0, "empty mask"
print("watershed voxels", int(d.sum()))
PY
