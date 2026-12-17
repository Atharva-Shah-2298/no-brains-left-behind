#!/usr/bin/env bash
case "${BEX_SPECIES:-}" in pig|dog) echo "not applicable: rodent-only (rat/rabbit) U-Net: empty mask on non-rodent (audit: pred_vox=0 all subjects)" >&2; exit 3;; esac
# CAMRI RodentMRISkullStripping wrapper (slug: camri).
# Usage: run_camri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask in the same grid/orientation as the input.
#
# Method: CAMRI RodentMRISkullStripping. This wraps the pretrained rat 2D U-Net
# (Keras/TF-era rat_brain-2d_unet.hdf5) via the repo sliding-window inference,
# loaded with the tf_keras legacy API. The repo also ships a classical PCNN3D
# pipeline and a 3D U-Net; only the rat 2D U-Net ships usable pretrained weights
# in this checkout, so that is what is wrapped here.
#
# The rat U-Net was trained on high-resolution rat MRI at ~0.1 mm isotropic and
# resamples internally to a target voxel size (-s). Its sliding-window inference
# uses 128x128 patches with stride 32, so the resampled in-plane grid MUST be at
# least 128 voxels or the patch loop runs zero iterations and returns an empty
# mask. We therefore pick -s so the resampled in-plane size is comfortably >=128
# (default 0.1 mm as the repo intends), and never let it exceed a value that
# would shrink the grid below the patch size.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
GPU="no"
if [ "${3:-}" = "--gpu" ]; then
    GPU="yes"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
PY="$M/envs/venvs/camri/bin/python"
DRIVER="$M/methods/camri_infer.py"

if [ "$GPU" = "no" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi
export TF_CPP_MIN_LOG_LEVEL=3

# Pick a resample voxel size. The repo default is 0.1 mm (what the rat U-Net was
# trained for). We cap it so the smaller of the two in-plane axes resamples to at
# least 160 voxels (>= the 128 patch size, with margin for the stride grid). This
# keeps behaviour identical to the repo on native-resolution rat MRI while making
# coarse functional inputs (e.g. 72x72 EPI at 0.4 mm) still produce a valid grid.
VOX="$("$PY" - "$IN" <<'PYEOF'
import sys
import SimpleITK as sitk
img = sitk.ReadImage(sys.argv[1])
size = img.GetSize()          # (x, y, z)
sp = img.GetSpacing()         # (sx, sy, sz)
# In-plane extent (physical mm) of the two smaller-index axes used by the U-Net
# sliding window (patch is over the last two array axes = SITK x,y).
extent_x = size[0] * sp[0]
extent_y = size[1] * sp[1]
min_extent = min(extent_x, extent_y)
target_min_vox = 160.0        # want resampled in-plane >= this on the short axis
v = 0.1                        # repo default for rat
# If 0.1 mm would give fewer than target_min_vox voxels on the short in-plane
# axis, shrink v so it does not; also never go absurdly small.
v = min(v, min_extent / target_min_vox)
v = max(0.02, v)
print(f"{v:.4f}")
PYEOF
)"

echo "CAMRI: resample voxsize=$VOX mm"

"$PY" "$DRIVER" "$IN" "$OUT" -s "$VOX"

if [ ! -s "$OUT" ]; then
    echo "ERROR: output mask not created: $OUT" >&2
    exit 1
fi

# Force strictly binary 0/1 uint8 in the input grid (driver already binarizes,
# this is a belt-and-suspenders guarantee for the harness contract).
"$PY" - "$OUT" <<'PYEOF'
import sys
import SimpleITK as sitk
img = sitk.ReadImage(sys.argv[1])
b = sitk.Cast(sitk.BinaryThreshold(img, 1, 65535, 1, 0), sitk.sitkUInt8)
b.CopyInformation(img)
sitk.WriteImage(b, sys.argv[1])
PYEOF

echo "CAMRI done: $OUT"
