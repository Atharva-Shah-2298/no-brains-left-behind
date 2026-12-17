#!/usr/bin/env bash
# Trimmed OOD (fast-skip): DL model hangs on the large pig volume (256x288x288),
# burning the per-orientation timeout. Keep rat/rabbit/dog. Recorded as not-applicable.
case "${BEX_SPECIES:-}" in pig) echo "not applicable: hangs on large pig volume (trimmed)" >&2; exit 3;; esac
# Brain extraction wrapper: deepbet (DL, human-trained)
# Usage: run_deepbet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as the input.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
USE_GPU=0
if [ "${3:-}" = "--gpu" ]; then
    USE_GPU=1
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"

if [ "$USE_GPU" -eq 0 ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

NO_GPU="True"
if [ "$USE_GPU" -eq 1 ]; then
    NO_GPU="False"
fi

TMP_MASK="$(mktemp --suffix=.nii.gz)"
trap 'rm -f "$TMP_MASK"' EXIT

"$PY" - "$IN" "$TMP_MASK" "$NO_GPU" <<'PYEOF'
import sys
from deepbet import run_bet

in_path, mask_path, no_gpu_str = sys.argv[1], sys.argv[2], sys.argv[3]
no_gpu = no_gpu_str == "True"
run_bet(input_paths=[in_path], mask_paths=[mask_path], no_gpu=no_gpu, skip_broken=False)
PYEOF

# Binarize (0/1) and preserve input grid/orientation
"$PY" - "$TMP_MASK" "$OUT" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib

src, dst = sys.argv[1], sys.argv[2]
img = nib.load(src)
data = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
out = nib.Nifti1Image(data, img.affine, img.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, dst)
PYEOF

echo "deepbet mask written to $OUT"
