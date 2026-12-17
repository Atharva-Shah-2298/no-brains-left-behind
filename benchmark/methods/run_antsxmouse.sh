#!/bin/bash
# Trimmed OOD (fast-skip): not run on pig|rabbit|dog to save compute; excluded from the table, not scored as 0.
case "${BEX_SPECIES:-}" in pig|rabbit|dog) echo "not applicable: mouse-only method on non-rodent (trimmed)" >&2; exit 3;; esac
# ANTsXMouse: mouse brain extraction via antspynet.mouse_brain_extraction (ANTsXNet).
# Produces a BINARY (0/1) brain mask NIfTI on the SAME grid/orientation as the input.
# Weights auto-download to the project weights cache on first run.
# Usage: run_antsxmouse.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -eo pipefail

IN="$1"; OUT="$2"
if [ -z "$IN" ] || [ -z "$OUT" ]; then
    echo "usage: run_antsxmouse.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"

# Modality for the mouse network: T2 by default (matches average-template samples).
MODALITY="${BEX_ANTSXMOUSE_MODALITY:-t2}"

# CPU by default; --gpu leaves CUDA visible.
if [ "${3:-}" != "--gpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

# Keep downloaded network weights inside the project weights dir for reproducibility.
ANTSXNET_CACHE="${BEX_ANTSXNET_CACHE:-$M/weights/antsxnet}"
export KERAS_HOME="${KERAS_HOME:-$M/weights/keras}"
mkdir -p "$ANTSXNET_CACHE" "$KERAS_HOME"

"$PY" - "$IN" "$OUT" "$MODALITY" "$ANTSXNET_CACHE" <<'PY'
import sys
import ants
import antspynet
from antspynet.utilities import set_antsxnet_cache_directory

in_path, out_path, modality, cache_dir = sys.argv[1:5]

# Redirect downloaded weights/templates into the project weights dir.
set_antsxnet_cache_directory(cache_dir)

img = ants.image_read(in_path)

# mouse_brain_extraction returns a foreground probability image on the input grid.
prob = antspynet.mouse_brain_extraction(
    img, modality=modality, return_isotropic_output=False, verbose=True
)
if isinstance(prob, dict):
    prob = prob.get("probability_image", list(prob.values())[0])

mask = ants.threshold_image(prob, 0.5, 1.0, 1, 0)
# Ensure geometry matches the input exactly (same grid/orientation).
mask = ants.copy_image_info(img, mask)
ants.image_write(mask, out_path)
print("wrote", out_path)
PY

# Guarantee strict 0/1 uint8 output via nibabel, preserving input affine/header.
"$PY" - "$OUT" "$IN" <<'PY'
import sys
import nibabel as nib
import numpy as np

out_path, in_path = sys.argv[1], sys.argv[2]
ref = nib.load(in_path)
m = nib.load(out_path)
data = (np.asanyarray(m.dataobj) > 0.5).astype("uint8")
out = nib.Nifti1Image(data, ref.affine, ref.header)
out.header.set_data_dtype("uint8")
nib.save(out, out_path)
PY

echo "ANTsXMouse mask written to $OUT"
