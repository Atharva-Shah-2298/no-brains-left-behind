#!/bin/bash
# Mouse Brain Extractor (MBE; MouseSuite, github.com/MouseSuite/MouseBrainExtractor @5d67d62):
# SwinUNETR + global positional encodings (-m mod5), weights MBE_weights.tar.gz
# (https://data.mousesuite.org/mbe/MBE_weights.tar.gz), post-processing --pp (README usage).
# Weight preset per README: anisotropy ratio (max/min voxel size) > 3 -> invivo_aniso with
# "-d 2 --patch_size 128" (2D coronal slice inference); otherwise invivo_iso (3D, patch 96).
# The input is reoriented (header only) to RAS so that axis 2 of the array (MONAI SliceInferer
# spatial_dim=1) is the coronal/anteroposterior axis the 2D model slides over, as in MouseSuite data;
# bex_finalize maps the mask back to the input axes. Same model for every species (no species switch).
# Usage: run_mbe.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
PY="$BEXM/envs/bex-rodent-torch/bin/python"
REPO="$BEXM/repos/MouseBrainExtractor"
WD="$BEXM/weights/mbe/MBE_weights"
bex_need "$PY" "$REPO/bin/run_mbe_predict_skullstrip.py" "$WD/invivo_iso/checkpoint_best.pth" "$WD/invivo_aniso/checkpoint_best.pth"
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO"
TMP="$(mktemp -d /tmp/bex_mbe.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
RATIO="$("$PY" - "$IN" "$TMP/in_ras.nii.gz" <<'PY'
import sys, numpy as np, nibabel as nib
img = nib.load(sys.argv[1])
d = np.asanyarray(img.dataobj).astype(np.float32)
if d.ndim > 3:
    d = d.reshape(d.shape[:3] + (-1,))[..., 0]
ras = nib.as_closest_canonical(nib.Nifti1Image(d, img.affine))
nib.save(ras, sys.argv[2])
z = np.array(img.header.get_zooms()[:3], float)
print(f"{z.max() / z.min():.3f}")
PY
)"
if awk -v r="$RATIO" 'BEGIN{exit !(r>3)}'; then
  SET=invivo_aniso; ARGS=(-d 2 --patch_size 128)
else
  SET=invivo_iso; ARGS=(-d 3)
fi
bex_prov mbe "$DEV" weights="$SET" anisotropy="$RATIO" model=mod5 pp=yes
"$PY" "$REPO/bin/run_mbe_predict_skullstrip.py" -i "$TMP/in_ras.nii.gz" --gen_posenc "$TMP/posenc.nii.gz" \
  -o "$TMP/mask.nii.gz" -n "$WD/$SET/checkpoint_best.pth" -m mod5 "${ARGS[@]}" --pp --dstype invivo \
  --device "$DEV" >&2
PRED="$TMP/mask.pp.nii.gz"
[ -f "$PRED" ] || { echo "mbe: no post-processed mask at $PRED" >&2; exit 1; }
bex_finalize "$PRED" "$IN" "$OUT"
