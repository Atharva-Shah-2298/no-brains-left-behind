#!/bin/bash
case "${BEX_SPECIES:-}" in pig|rabbit|dog) echo "not applicable: rodent-only (rat) SAM pipeline: empty mask on non-rodent (audit: pred_vox=0 all subjects)" >&2; exit 3;; esac
# SAMson: automated brain extraction for rodents using the Segment Anything Model.
# Repo: CanalsLab/SAMson (full-auto mode). Family FM, intended species rat.
#
# Usage: run_samson.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask NIfTI in the same grid/orientation as the input.
#
# All environment setup happens inside this wrapper. Dependencies (segment_anything,
# dipy, opencv, scikit-image, nibabel, scipy, torch) are provided by the shared
# bex-dl conda env; no writes are made into it.

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: run_samson.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 1
fi

IN="$1"
OUT="$2"
DEVICE="cpu"
if [ "${3:-}" = "--gpu" ]; then
    DEVICE="cuda"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
PY="$M/envs/conda/bex-dl/bin/python"
INFER="$M/methods/samson_infer.py"
CKPT="$M/weights/sam_vit_h_4b8939.pth"
TEMPLATE="$M/weights/SAMson/anat_template_FP.nii"

if [ "$DEVICE" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

"$PY" "$INFER" "$IN" "$OUT" \
    --checkpoint "$CKPT" \
    --template "$TEMPLATE" \
    --device "$DEVICE"

exit 0
