#!/bin/bash
# AIDAmri brain extraction wrapper (rodent pipeline, default FSL BET path).
# Usage: run_aidamri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Reproduces AIDAmri bin/common/bet.py applyBET (use_bet4animal=False):
#   scale affine 10x -> LPI header world-swap -> FSL BET robust -> unscale.
# Writes a BINARY 0/1 brain mask on the ORIGINAL input grid/orientation.
set -euo pipefail

IN="$1"
OUT="$2"
# --gpu ignored: FSL BET is CPU only.

M=/N/scratch/atsubhas/brain-extraction-methods
AIDA="$M/envs/repos/AIDAmri"
VENV="$M/envs/venvs/aidamri"

# ---- FSL ----
module load fsl/6.0.7.18 >/dev/null 2>&1 || true
if [ -z "${FSLDIR:-}" ]; then
    export FSLDIR=/N/soft/sles15sp6/fsl/6.0.7.18
    export PATH="$FSLDIR/bin:$PATH"
fi
export FSLOUTPUTTYPE=NIFTI_GZ

PY="$VENV/bin/python"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/aidamri.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

"$PY" - "$IN" "$OUT" "$WORK" "$AIDA" << 'PYEOF'
import os
import shutil
import sys

import nibabel as nib
import numpy as np

in_path, out_path, work, aida = sys.argv[1:5]

# Import AIDAmri's shared BET implementation.
sys.path.insert(0, os.path.join(aida, "bin"))
from common.bet import applyBET  # noqa: E402

# applyBET writes its outputs next to the input file, so stage a writable copy.
staged = os.path.join(work, "input.nii.gz")
shutil.copyfile(in_path, staged)

# Default AIDAmri T2/fMRI preprocessing brain-extraction parameters
# (preProcessing_T2.py: frac=0.15, radius=45, horizontal_gradient=0.0,
#  bet method "bet" -> use_bet4animal=False, robust center estimation).
out_img_path, mask_path = applyBET(
    input_file=staged,
    frac=0.15,
    radius=45,
    horizontal_gradient=0.0,
    use_bet4animal=False,
    center=None,
    return_mask=True,
    output_path=work,
    verbose=True,
)

if not os.path.exists(mask_path):
    print(f"ERROR: BET mask not produced at {mask_path}", file=sys.stderr)
    sys.exit(3)

# Re-stamp the mask onto the ORIGINAL input grid/orientation and binarize.
# applyBET keeps the voxel array shape identical to the input (it only
# rescales the affine by 10x then 0.1x), so the array aligns voxel-for-voxel.
ref = nib.load(in_path)
mask_arr = nib.load(mask_path).get_fdata()

if mask_arr.shape != ref.shape[:3]:
    print(
        f"ERROR: mask shape {mask_arr.shape} != input {ref.shape[:3]}",
        file=sys.stderr,
    )
    sys.exit(4)

binary = (mask_arr > 0.5).astype(np.uint8)
hdr = ref.header.copy()
hdr.set_data_dtype(np.uint8)
out = nib.Nifti1Image(binary, ref.affine, header=hdr)
out.set_qform(ref.affine, code=int(ref.header["qform_code"]) or 1)
out.set_sform(ref.affine, code=int(ref.header["sform_code"]) or 1)
nib.save(out, out_path)

print(f"AIDAmri BET done: {int(binary.sum())} mask voxels -> {out_path}")
PYEOF

# Sanity: output must exist and be non-empty.
if [ ! -s "$OUT" ]; then
    echo "ERROR: output mask missing or empty: $OUT" >&2
    exit 5
fi
exit 0
