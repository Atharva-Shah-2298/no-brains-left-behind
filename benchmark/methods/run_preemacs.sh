#!/bin/bash
# PREEMACS brain extraction (Module 1 / PREEMASK deepbrain CNN) wrapper.
# Usage: run_preemacs.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask NIfTI in the SAME grid/orientation as input.
# The macaque-trained frozen TF1 graph (graph.pb) predicts a probability volume at
# 128^3, which is resized back to the input grid; threshold at 0.5 gives the mask.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: run_preemacs.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
  exit 2
fi

IN="$1"
OUT="$2"
shift 2 || true

M=/N/scratch/atsubhas/brain-extraction-methods
REPO="$M/envs/repos/PREEMACS/monkey_deepbrain"
VENV="$M/envs/venvs/preemacs"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  echo "ERROR: venv python not found at $PY (sbatch SETUP must create it)" >&2
  exit 3
fi

export PYTHONPATH="$REPO:${PYTHONPATH:-}"
# Force CPU unless --gpu passed; TF1 CPU is fine for a single 128^3 inference.
if [ "${1:-}" != "--gpu" ]; then
  export CUDA_VISIBLE_DEVICES=""
fi

"$PY" - "$IN" "$OUT" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib
from skimage.transform import resize
from deepbrain import Extractor

in_path, out_path = sys.argv[1], sys.argv[2]

img_nii = nib.load(in_path)
affine = img_nii.affine
header = img_nii.header
data = np.asanyarray(img_nii.dataobj).astype(np.float32)

extractor = Extractor()
prob = extractor.run(data)               # resized back to input shape by extractor
prob = np.asarray(prob, dtype=np.float32)
if prob.shape != data.shape:             # safety: force to input grid
    prob = resize(prob, data.shape, mode="constant", anti_aliasing=True)

mask = (prob > 0.5).astype(np.uint8)     # binary 0/1

out_nii = nib.Nifti1Image(mask, affine, header)
out_nii.set_data_dtype(np.uint8)
nib.save(out_nii, out_path)

print("PREEMACS_MASK_VOXELS=%d" % int(mask.sum()), file=sys.stderr)
PYEOF

echo "wrote $OUT"
