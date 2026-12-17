#!/bin/bash
# PUMBA brain extraction wrapper.
# Usage: run_pumba.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as input.
set -euo pipefail

IN="$1"
OUT="$2"

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"
REPO="$M/envs/repos/PUMBA"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
RAW="$TMP/pumba_raw.nii.gz"

# Run PUMBA torch inference from inside the repo (weights + utils are repo-local).
# transform_method=resize is the more stable option per the README.
cd "$REPO"
"$PY" pumba_testing_torch.py "$IN" "$RAW" resize

# PUMBA emits a multi-label output (0/1/2). Binarize any nonzero label to 1,
# and resample onto the exact input grid to guarantee matching geometry.
"$PY" - "$IN" "$RAW" "$OUT" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

in_path, raw_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
ref = nib.load(in_path)
raw = nib.load(raw_path)

# Binarize (any brain label > 0 -> 1).
data = np.asarray(raw.get_fdata())
bin_img = nib.Nifti1Image((data > 0.5).astype(np.uint8), raw.affine, raw.header)

# Ensure identical grid/orientation as the input.
same_shape = bin_img.shape == ref.shape
same_affine = np.allclose(bin_img.affine, ref.affine, atol=1e-4)
if same_shape and same_affine:
    out = bin_img
else:
    out = resample_from_to(bin_img, (ref.shape, ref.affine), order=0)

mask = (np.asarray(out.get_fdata()) > 0.5).astype(np.uint8)
res = nib.Nifti1Image(mask, ref.affine, ref.header)
res.set_data_dtype(np.uint8)
nib.save(res, out_path)
print("PUMBA_MASK_VOXELS", int(mask.sum()))
PYEOF

echo "PUMBA wrote $OUT"
