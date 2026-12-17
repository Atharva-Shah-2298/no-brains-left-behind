#!/bin/bash
# SynthStrip (DL, cross-species claim) -> binary brain mask.
# BR200 blocks apptainer, so we use the pip package nipreps-synthstrip (pure PyTorch
# reimplementation of FreeSurfer SynthStrip) from an isolated venv, plus the official
# synthstrip.1.pt weights fetched from the FreeSurfer distribution server.
# Usage: run_synthstrip.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
#
# SMALL-BRAIN FOV FIX (fairness): SynthStrip conforms every input to 1 mm isotropic
# internally. A ~2.5 cm rat/rabbit brain then spans only ~25 voxels, far outside the
# human ~150-voxel apparent scale the network expects, so it errors ("argmax of an
# empty sequence") or grossly under-segments. Measured on native input: rat Dice 0.00
# (crash), rabbit 0.03, dog 0.48. Inflating the voxel SPACING so the brain occupies a
# human-sized field of view before inference fixes this: rat 0.69-0.78, rabbit ~0.80,
# dog 0.73 (validated, sbatch ss_diag). This mirrors the identical human-scale-FOV
# preprocessing run_robex.sh already applies to ROBEX, so applying it here removes a
# harness inconsistency (ROBEX got the rescale, SynthStrip did not). Inflating spacing
# keeps the voxel grid 1:1, so the mask maps straight back onto the input grid. Large
# brains (pig, human: max FOV >= 150 mm) are passed through unchanged (scale clamped),
# so their scores are unaffected.
set -eo pipefail

IN="$1"
OUT="$2"
[ -z "$IN" ] || [ -z "$OUT" ] && { echo "usage: run_synthstrip.sh <in> <out_mask> [--gpu]" >&2; exit 2; }

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/venvs/synthstrip/bin/python"
IOPY="$M/envs/conda/bex-dl/bin/python"
MODEL="$M/weights/synthstrip/synthstrip.1.pt"

GPU_FLAG=""
if [ "${3:-}" = "--gpu" ]; then
  GPU_FLAG="-g"
else
  export CUDA_VISIBLE_DEVICES=""
fi

TMP="$(mktemp -d)"
trap "rm -rf $TMP" EXIT

# Build the (possibly FOV-normalised) volume SynthStrip will see. Writes "1" to
# flag.txt iff it inflated the FOV, so we know to restamp the original geometry.
SS_IN="$TMP/ss_in.nii.gz"
"$IOPY" - "$IN" "$SS_IN" "$TMP/flag.txt" <<'PY'
import sys
import numpy as np
import nibabel as nib

src, dst, flag = sys.argv[1], sys.argv[2], sys.argv[3]
im = nib.load(src)
zooms = np.array(im.header.get_zooms()[:3], float)
shape = np.array(im.shape[:3], float)
maxfov = float((shape * zooms).max())
rescaled = 0
if maxfov < 150.0:  # small-animal brain -> inflate FOV to ~human scale (180 mm)
    scale = 180.0 / maxfov
    newz = zooms * scale
    R = im.affine[:3, :3].copy()
    dc = R / np.linalg.norm(R, axis=0, keepdims=True)
    newR = dc * newz
    aff = np.eye(4)
    aff[:3, :3] = newR
    aff[:3, 3] = -newR.dot((shape - 1) / 2.0)
    out = nib.Nifti1Image(np.asanyarray(im.dataobj), aff)
    out.header.set_zooms(tuple(newz))
    nib.save(out, dst)
    rescaled = 1
else:
    nib.save(im, dst)
with open(flag, "w") as fh:
    fh.write(str(rescaled))
PY
RESCALED="$(cat "$TMP/flag.txt")"

# nipreps SynthStrip writes a 0/1 uint8 mask in its input grid/orientation.
"$PY" -m nipreps.synthstrip -i "$SS_IN" -m "$TMP/mask.nii.gz" --model "$MODEL" $GPU_FLAG

# Binarize; when we inflated the FOV the mask shares the input voxel grid 1:1, so
# we re-stamp the ORIGINAL affine/header (voxel array order is identical).
"$IOPY" - "$TMP/mask.nii.gz" "$IN" "$OUT" "$RESCALED" <<'PY'
import sys
import nibabel as nb
import numpy as np

mask_path, in_path, out_path, rescaled = sys.argv[1:5]
m = nb.load(mask_path)
ref = nb.load(in_path)
data = (np.asanyarray(m.dataobj) > 0.5).astype("uint8")
if data.shape != ref.shape[:3]:
    raise SystemExit(f"mask shape {data.shape} != input {ref.shape[:3]}")
hdr = ref.header.copy()
hdr.set_data_dtype("uint8")
nb.Nifti1Image(data, ref.affine, hdr).to_filename(out_path)
print(f"synthstrip mask voxels {int(data.sum())} rescaled={rescaled}")
PY

echo "SynthStrip mask written to: $OUT"
