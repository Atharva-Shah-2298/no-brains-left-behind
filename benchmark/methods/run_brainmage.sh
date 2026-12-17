#!/usr/bin/env bash
# Trimmed OOD (fast-skip): DL model hangs on the large pig volume (256x288x288),
# burning the per-orientation timeout. Keep rat/rabbit/dog. Recorded as not-applicable.
case "${BEX_SPECIES:-}" in pig) echo "not applicable: hangs on large pig volume (trimmed)" >&2; exit 3;; esac
# BrainMaGe (Brain Mask Generator) wrapper for the brain-extraction benchmark.
# Family: deep learning (3D Res-U-Net, modality-agnostic). Trained on human MRI.
# Usage: run_brainmage.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask NIfTI in the same grid/orientation as the input.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
DEVICE="cpu"
if [ "${3:-}" = "--gpu" ]; then
    DEVICE="0"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
REPO="$M/envs/repos/BrainMaGe"
PY="$M/envs/venvs/brainmage/bin/python"
WEIGHTS="$REPO/BrainMaGe/weights/resunet_ma.pt"

if [ ! -f "$WEIGHTS" ] || [ "$(stat -c%s "$WEIGHTS")" -lt 1000000 ]; then
    echo "ERROR: BrainMaGe weights missing or truncated at $WEIGHTS" >&2
    exit 3
fi

if [ "$DEVICE" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

"$PY" - "$IN" "$OUT" "$WEIGHTS" "$DEVICE" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib
from BrainMaGe.tester.test_single_run import infer_single_ma

in_path, out_path, weights, device = sys.argv[1:5]

# BrainMaGe writes a mask (already thresholded, largest-CC kept) to out_path,
# resampled back to the input grid using the input affine.
infer_single_ma(in_path, out_path, weights, mask_path=None, device=device)

# Enforce a strict binary 0/1 uint8 mask on the input grid.
out_nib = nib.load(out_path)
mask = (np.asarray(out_nib.dataobj) > 0.5).astype(np.uint8)
src = nib.load(in_path)
if mask.shape != src.shape:
    raise SystemExit(
        "ERROR: mask shape %s != input shape %s" % (mask.shape, src.shape)
    )
hdr = src.header.copy()
hdr.set_data_dtype(np.uint8)
nib.save(nib.Nifti1Image(mask, src.affine, hdr), out_path)
print("Mask voxels:", int(mask.sum()), "of", int(mask.size))
PYEOF

echo "BrainMaGe wrapper done: $OUT"
