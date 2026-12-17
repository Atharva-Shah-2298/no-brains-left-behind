#!/bin/bash
# ResTLU-Net brain extraction wrapper (macaque, U-Net + residual structure).
# Contract: run_restlunet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Emits a binary (0/1) brain mask in the same grid/orientation as the input.
#
# NOTE ON WEIGHTS: ResTLU-Net ships no pretrained weights in the repo. The
# authors distribute the trained model only via Baidu Netdisk (login gated,
# not scriptable). Place a checkpoint at one of the WEIGHTS candidates below
# and this wrapper will run end to end.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: run_restlunet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 1
fi

IN_IMG="$1"
OUT_MASK="$2"
USE_GPU="no"
if [ "${3:-}" = "--gpu" ]; then
    USE_GPU="yes"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
REPO="$M/envs/repos/ResTLU-Net"
PY="$M/envs/conda/bex-dl/bin/python"

# Locate a ResTLU-Net checkpoint.
WEIGHTS=""
for cand in \
    "$M/weights/restlunet/best_model.pth" \
    "$M/weights/restlunet/best.pth" \
    "$M/weights"/restlunet/*.pth \
    "$M/weights"/restlunet/*.pt ; do
    if [ -f "$cand" ]; then
        WEIGHTS="$cand"
        break
    fi
done

if [ -z "$WEIGHTS" ]; then
    echo "ERROR: no ResTLU-Net checkpoint found under $M/weights/restlunet/." >&2
    echo "The repo ships no weights; obtain the trained model from the authors" >&2
    echo "(README Baidu Netdisk link) and place it at $M/weights/restlunet/best_model.pth" >&2
    exit 3
fi

if [ "$USE_GPU" = "yes" ]; then
    unset CUDA_VISIBLE_DEVICES || true
else
    export CUDA_VISIBLE_DEVICES=""
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# predict_volumes writes <inputbasename>_<suffix>.nii.gz into the out dir,
# already as a binary largest-connected-component mask in the input grid.
SUFFIX="restlunet_mask"
( cd "$REPO" && "$PY" Skull-removal.py \
    -in "$IN_IMG" \
    -model "$WEIGHTS" \
    -out "$WORK" \
    -suffix "$SUFFIX" )

# Resolve the produced file (strip .nii / .nii.gz like the tool does).
base="$(basename "$IN_IMG")"
name="${base%.gz}"
name="${name%.nii}"
PRED="$WORK/${name}_${SUFFIX}.nii.gz"

if [ ! -f "$PRED" ]; then
    PRED="$(find "$WORK" -name "*_${SUFFIX}.nii.gz" | head -n1)"
fi
if [ ! -f "$PRED" ]; then
    echo "ERROR: ResTLU-Net produced no output mask." >&2
    exit 4
fi

# Binarize (0/1) and copy to the requested output path, preserving grid.
"$PY" - "$PRED" "$OUT_MASK" <<'PYEOF'
import sys
import nibabel as nib
import numpy as np

pred_path, out_path = sys.argv[1], sys.argv[2]
img = nib.load(pred_path)
mask = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
out = nib.Nifti1Image(mask, img.affine, img.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, out_path)
print("wrote", out_path, "nonzero voxels:", int(mask.sum()))
PYEOF

echo "ResTLU-Net done: $OUT_MASK"
