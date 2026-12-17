#!/bin/bash
# Trimmed OOD (fast-skip): not run on pig|rabbit|dog to save compute; excluded from the table, not scored as 0.
case "${BEX_SPECIES:-}" in pig|rabbit|dog) echo "not applicable: mouse-only method on non-rodent (trimmed)" >&2; exit 3;; esac
# Mouse Brain Extractor (MBE) wrapper for the cross-species brain-extraction benchmark.
# Method family: DL (SwinUNETR + global positional encodings). Intended species: mouse.
#
# Usage: run_mbe.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask NIfTI in the SAME grid/orientation as the input.
#
# The MBE inference script keeps the prediction in the native voxel grid (it applies
# only LoadImaged, EnsureChannelFirstd, NormalizeIntensityd; no resample/reorient) and
# saves with the original affine, so the output shares the input grid. We use the
# invivo_iso 3D weights since the smoke sample is isotropic.

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
DEVICE="cpu"
if [ "${3:-}" = "--gpu" ]; then
    DEVICE="cuda"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
REPO="$M/envs/repos/MouseBrainExtractor"
PY="$M/envs/venvs/mbe/bin/python"
# POLICY: give the method its BEST documented configuration (applied uniformly).
# MBE ships invivo_iso / invivo_aniso weight sets; its README says aniso is for
#   "in vivo anisotropic datasets ... where anisotropy ratio > 3 (invivo_aniso)"
# Our scored rat is 256x256x12 @ 0.1x0.1x1.0mm = ratio 10.0, so aniso is the
# author-indicated choice. We TESTED both (2026-07-16, canonical, sbatch verify_round2):
#   invivo_aniso (-d 2) -> Dice 0.092
#   invivo_iso   (-d 3) -> Dice 0.380  (n=20)
# The author-indicated weights score WORSE on our data, so we run iso (the better of the
# two) and document the aniso result rather than quietly taking the lower number.
# NOTE (separate validity issue): MBE's target is not our target - its mask EXCLUDES
# olfactory bulb and cerebellum, which our GT includes, so its Dice is depressed for a
# reason no configuration can fix. See AUDIT_ROUND2_FINDINGS.md.
WEIGHTS="${MBE_WEIGHTS:-$M/weights/MBE/MBE_weights/invivo_iso/checkpoint_best.pth}"
MBE_D="${MBE_DFLAG:-3}"

if [ "$DEVICE" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
POS="$WORK/posenc.nii.gz"
RAW="$WORK/mask.nii.gz"

cd "$REPO"
"$PY" bin/run_mbe_predict_skullstrip.py \
    -i "$IN" \
    --gen_posenc "$POS" \
    -o "$RAW" \
    -n "$WEIGHTS" \
    -m mod5 \
    -d "$MBE_D" \
    --pp \
    --dstype invivo \
    --device "$DEVICE"

# Prefer the post-processed mask (hole filling + largest connected component) when present.
PP="${RAW%.nii*}.pp.nii.gz"
SRC="$RAW"
if [ -f "$PP" ]; then
    SRC="$PP"
fi

# Binarize (0/1) and write in the input grid.
"$PY" -c "
import sys
import numpy as np
import nibabel as nib
src, out = sys.argv[1], sys.argv[2]
nii = nib.load(src)
data = (np.asarray(nii.dataobj) > 0.5).astype(np.uint8)
nib.save(nib.Nifti1Image(data, nii.affine, nii.header), out)
print('mask voxels:', int(data.sum()), 'of', int(data.size))
" "$SRC" "$OUT"

echo "MBE done: $OUT"
