#!/usr/bin/env bash
case "${BEX_SPECIES:-}" in rat) echo "not applicable: pig-only 2.5D U-Net: empty mask on rat (audit: pred_vox=0 all subjects)" >&2; exit 3;; esac
# PigBET wrapper: 2.5D U-Net (EfficientNet-B3) pig brain extraction, majority vote.
# Usage: run_pigbet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask NIfTI in the same grid/orientation as input.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 1
fi

IN="$1"
OUT="$2"
GPU_FLAG="${3:-}"

M=/N/scratch/atsubhas/brain-extraction-methods
REPO="$M/envs/repos/PigBET"
WEIGHTS="$M/weights/PigBET"
VENV="$M/envs/venvs/pigbet"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
    echo "PigBET venv python not found at $PY (create it in the sbatch SETUP)." >&2
    exit 1
fi

DEVICE="cpu"
if [ "$GPU_FLAG" = "--gpu" ]; then
    DEVICE="cuda"
else
    export CUDA_VISIBLE_DEVICES=""
fi

# Isolated work area on scratch.
WORK="$(mktemp -d "${TMPDIR:-/tmp}/pigbet.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

IMG_DIR="$WORK/images"
STUDY="$WORK/study"
mkdir -p "$IMG_DIR"

# Stage input under a fixed prefix; suffix "" means match any NIfTI.
#
# Two preprocessing steps, both required for PigBET to fire:
#
# 1) Orientation. PigBET is a 2.5D model that slices along fixed array axes
#    (sag=axis2, cor=axis1, ax=axis0). It was trained in an approximately IAL layout
#    (array axis0 = superior/inferior, axis1 = anterior/posterior, axis2 = left/right),
#    the same pose as its bundled reference triptych. Fed a volume in any other
#    orientation, each view model receives the wrong anatomical plane and predicts an
#    almost empty mask (verified: native LSA gives Dice 0.0025, correct orientation
#    gives 0.72 on the same in-distribution volume). We therefore reorient the input to
#    the closest IAL frame before inference and map the mask back to the original grid.
#
# 2) Intensity. PigBET normalizes each volume with a plain global min-max to 0-255. A
#    hot intensity tail then compresses brain tissue into a tiny dark band. We robustly
#    clip to a high percentile first so tissue spans the full range like training data.
PREFIX="pigbetcase"
STAGED="$IMG_DIR/${PREFIX}.nii.gz"
"$PY" - "$IN" "$STAGED" <<'PY'
import sys
import numpy as np
import nibabel as nib
from nibabel.orientations import (
    axcodes2ornt,
    io_orientation,
    ornt_transform,
    apply_orientation,
    inv_ornt_aff,
)

src_path, out_path = sys.argv[1], sys.argv[2]
img = nib.load(src_path)
data = np.asarray(img.get_fdata(), dtype=np.float32)

# Robust intensity clip (in the original frame; orientation does not affect intensities).
finite = data[np.isfinite(data)]
lo = float(np.percentile(finite, 0.5))
hi = float(np.percentile(finite, 99.5))
if hi <= lo:
    hi = float(finite.max())
    lo = float(finite.min())
clipped = np.clip(data, lo, hi).astype(np.float32)

# Reorient to PigBET's training frame (IAL). Record the exact source orientation so the
# predicted mask can be mapped back to the original grid without guessing.
src_ornt = io_orientation(img.affine)
tgt_ornt = axcodes2ornt(("I", "A", "L"))
to_tgt = ornt_transform(src_ornt, tgt_ornt)
reoriented = apply_orientation(clipped, to_tgt)
new_affine = img.affine @ inv_ornt_aff(to_tgt, clipped.shape)

out = nib.Nifti1Image(reoriented, affine=new_affine)
out.header.set_data_dtype(np.float32)
nib.save(out, out_path)

src_ax = "".join(nib.aff2axcodes(img.affine))
tgt_ax = "".join(nib.aff2axcodes(new_affine))
print(
    f"staged input lo={lo:.1f} hi={hi:.1f} reorient {src_ax}->{tgt_ax} "
    f"shape {clipped.shape}->{reoriented.shape}"
)
PY

cd "$REPO/inference"

"$PY" inference.py \
    --images_dir "$IMG_DIR" \
    --study_name "$STUDY" \
    --model_sag_path "$WEIGHTS/Unet_efficientnet-b3_sag_state.pth" \
    --model_cor_path "$WEIGHTS/Unet_efficientnet-b3_cor_state.pth" \
    --model_ax_path "$WEIGHTS/Unet_efficientnet-b3_ax_state.pth" \
    --encoder_type efficientnet-b3 \
    --device "$DEVICE" \
    --image_suffix ""

FINAL="$STUDY/final_out/${PREFIX}_mask.nii.gz"
if [ ! -f "$FINAL" ]; then
    echo "PigBET produced no final mask at $FINAL" >&2
    ls -R "$STUDY" >&2 || true
    exit 1
fi

# Binarize (0/1) into OUT. The mask is in PigBET's IAL frame; invert the staging
# reorientation so the mask lands on the original source grid/orientation.
"$PY" - "$FINAL" "$IN" "$OUT" <<'PY'
import sys
import numpy as np
import nibabel as nib
from nibabel.orientations import (
    apply_orientation,
    axcodes2ornt,
    io_orientation,
    ornt_transform,
)

mask_path, src_path, out_path = sys.argv[1:4]
src = nib.load(src_path)
mask_data = (np.asarray(nib.load(mask_path).get_fdata()) > 0.5).astype(np.uint8)

# Recompute the exact inverse (IAL -> source frame) from the affines so the mapping is
# unambiguous. This is the inverse of the source->IAL transform used at staging time.
src_ornt = io_orientation(src.affine)
tgt_ornt = axcodes2ornt(("I", "A", "L"))
back = ornt_transform(tgt_ornt, src_ornt)
mask_src = apply_orientation(mask_data, back).astype(np.uint8)

if mask_src.shape != src.shape[:3]:
    raise SystemExit(f"mask shape {mask_src.shape} != source {src.shape[:3]}")

out = nib.Nifti1Image(mask_src, affine=src.affine, header=src.header.copy())
out.header.set_data_dtype(np.uint8)
nib.save(out, out_path)
print(f"wrote {out_path} voxels={int(mask_src.sum())}")
PY

exit 0
