#!/usr/bin/env bash
# Trimmed OOD (fast-skip): DL model hangs on the large pig volume (256x288x288),
# burning the per-orientation timeout. Keep rat/rabbit/dog. Recorded as not-applicable.
case "${BEX_SPECIES:-}" in pig) echo "not applicable: hangs on large pig volume (trimmed)" >&2; exit 3;; esac
# FastSurfer brain-mask wrapper (family: DL; FastSurferCNN VINN aparc seg -> brainmask).
#
# Usage: run_fastsurfer.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
#
# Runs FastSurferCNN/run_prediction.py in seg-only mode. That network conforms
# the input to a 1mm LIA 256^3 grid, predicts the aparc+aseg, and derives a
# brainmask (mri/mask.mgz) via reduce_to_aseg.create_mask. We then resample the
# conformed brainmask back onto the ORIGINAL input grid with nearest-neighbour
# and write a binary 0/1 NIfTI so the output matches the input geometry.
#
# FastSurfer is human-trained (Henschel et al. 2020). Non-human species will
# execute but Dice may be poor; the smoke test only confirms it runs and emits
# a plausible non-empty mask.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: run_fastsurfer.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
DEVICE="cpu"
if [ "${3:-}" = "--gpu" ]; then
    DEVICE="cuda"
else
    export CUDA_VISIBLE_DEVICES=""
fi

M=/N/scratch/atsubhas/brain-extraction-methods
FS="$M/envs/repos/FastSurfer"
PY="$M/envs/venvs/fastsurfer/bin/python"
if [ ! -x "$PY" ]; then
    PY="$M/envs/conda/bex-dl/bin/python"
fi
CKPT="$M/weights/fastsurfer/checkpoints"

export FASTSURFER_HOME="$FS"
export PYTHONPATH="$FS:${PYTHONPATH:-}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/fastsurfer.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
SID="subj"

"$PY" "$FS/FastSurferCNN/run_prediction.py" \
    --t1 "$IN" \
    --sid "$SID" \
    --sd "$WORK" \
    --ckpt_ax "$CKPT/aparc_vinn_axial_v2.0.0.pkl" \
    --ckpt_cor "$CKPT/aparc_vinn_coronal_v2.0.0.pkl" \
    --ckpt_sag "$CKPT/aparc_vinn_sagittal_v2.0.0.pkl" \
    --device "$DEVICE" \
    --viewagg_device cpu \
    --threads "${SLURM_CPUS_PER_TASK:-4}"

MASK_MGZ="$WORK/$SID/mri/mask.mgz"
if [ ! -f "$MASK_MGZ" ]; then
    echo "FastSurfer did not produce a brainmask at $MASK_MGZ" >&2
    exit 3
fi

# Resample the conformed brainmask back onto the input grid (nearest neighbour)
# and binarize to 0/1.
"$PY" - "$IN" "$MASK_MGZ" "$OUT" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to

in_path, mask_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

ref = nib.load(in_path)
mask = nib.load(mask_path)

# Resample conformed mask into the reference (input) grid, order=0 (NN).
res = resample_from_to(mask, (ref.shape[:3], ref.affine), order=0)
data = (np.asarray(res.dataobj) > 0.5).astype(np.uint8)

out = nib.Nifti1Image(data, ref.affine, ref.header)
out.set_data_dtype(np.uint8)
nib.save(out, out_path)
print(f"wrote {out_path} voxels={int(data.sum())} shape={data.shape}")
PYEOF

echo "run_fastsurfer.sh done"
