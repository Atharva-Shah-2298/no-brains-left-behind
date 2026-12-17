#!/bin/bash
# Trimmed OOD (fast-skip): not run on pig|rabbit|dog to save compute; excluded from the table, not scored as 0.
case "${BEX_SPECIES:-}" in pig|rabbit|dog) echo "not applicable: mouse-only method on non-rodent (trimmed)" >&2; exit 3;; esac
# ANTsPyNet (DL family) brain extraction -> binary mask.
# Uses antspynet.mouse_brain_extraction for the animal (mouse) mode; the human mode
# antspynet.brain_extraction(img, modality="t1") also works with this same package.
# Weights auto-download on first run (cached under ANTSXNET cache dir).
# Usage: run_antspynet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -eo pipefail

IN="$1"; OUT="$2"
if [ -z "$IN" ] || [ -z "$OUT" ]; then
    echo "usage: run_antspynet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"

# Mode selection: default animal (mouse) mode. Override with BEX_ANTSPYNET_MODE=human.
MODE="${BEX_ANTSPYNET_MODE:-mouse}"

# CPU by default; --gpu leaves CUDA visible.
if [ "${3:-}" != "--gpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

# Keep downloaded network weights inside the project weights dir for reproducibility.
ANTSXNET_CACHE="${BEX_ANTSXNET_CACHE:-$M/weights/antsxnet}"
export KERAS_HOME="${KERAS_HOME:-$M/weights/keras}"
mkdir -p "$ANTSXNET_CACHE" "$KERAS_HOME"

"$PY" - "$IN" "$OUT" "$MODE" "$ANTSXNET_CACHE" <<'PY'
import sys
import ants
import antspynet
from antspynet.utilities import set_antsxnet_cache_directory

in_path, out_path, mode, cache_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

# Redirect downloaded weights/templates into the project weights dir.
set_antsxnet_cache_directory(cache_dir)

img = ants.image_read(in_path)

if mode == "human":
    prob = antspynet.brain_extraction(img, modality="t1", verbose=True)
    if isinstance(prob, dict):
        # some modalities return a dict of probability images; take brain foreground
        prob = prob.get("segmentation_image", list(prob.values())[0])
else:
    prob = antspynet.mouse_brain_extraction(
        img, modality="t2", return_isotropic_output=False, verbose=True
    )

# prob is a foreground probability image on the input grid; binarize at 0.5.
mask = ants.threshold_image(prob, 0.5, 1.0, 1, 0)
# ensure geometry matches the input exactly
mask = ants.copy_image_info(img, mask)
ants.image_write(mask, out_path)
print("wrote", out_path)
PY

# Guarantee strict 0/1 integer output via nibabel.
"$PY" - "$OUT" <<'PY'
import sys
import nibabel as nib
import numpy as np

p = sys.argv[1]
im = nib.load(p)
data = (np.asanyarray(im.dataobj) > 0.5).astype("uint8")
out = nib.Nifti1Image(data, im.affine, im.header)
out.header.set_data_dtype("uint8")
nib.save(out, p)
PY

echo "ANTsPyNet mask written to $OUT"
