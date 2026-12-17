#!/bin/bash
# SHERM: SHape descriptor selected Extremal Regions after Morphological
# filtering. Classical morphological rodent (rat/mouse) skull stripping.
# Requires MATLAB (Image Processing Toolbox), VLFeat MEX, and NIfTI_tools,
# all staged under the methods environment.
#
# Usage: run_sherm.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# The --gpu flag is accepted but ignored (SHERM is CPU-only).
#
# The target animal defaults to rat and can be overridden with
# SHERM_ANIMAL=mouse. Isotropy is auto-detected from the voxel dimensions.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: run_sherm.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"

M="/N/scratch/atsubhas/brain-extraction-methods"
DRIVER_DIR="$M/methods/sherm_matlab"
BEX_PY="$M/envs/conda/bex-dl/bin/python"

module load matlab/2025a >/dev/null 2>&1 || true

export SHERM_IN="$IN"
export SHERM_OUT="$OUT"
export SHERM_ANIMAL="${SHERM_ANIMAL:-rat}"

# Run the MATLAB driver headless.
( cd "$DRIVER_DIR" && matlab -nodisplay -nosplash -batch "sherm_driver" )

if [ ! -f "$OUT" ]; then
    echo "SHERM: output mask was not created" >&2
    exit 1
fi

# Binarize to strict 0/1 uint8 while preserving the input grid and header.
"$BEX_PY" - "$OUT" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib

path = sys.argv[1]
img = nib.load(path)
data = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
out = nib.Nifti1Image(data, img.affine, img.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, path)
n = int(data.sum())
print(f"SHERM: binarized mask, {n} foreground voxels")
if n == 0:
    sys.exit(3)
PYEOF

echo "SHERM: done -> $OUT"
