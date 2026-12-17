#!/usr/bin/env bash
# Trimmed OOD (fast-skip): DL model hangs on the large pig volume (256x288x288),
# burning the per-orientation timeout. Keep rat/rabbit/dog. Recorded as not-applicable.
case "${BEX_SPECIES:-}" in pig) echo "not applicable: hangs on large pig volume (trimmed)" >&2; exit 3;; esac
# HD-BET brain extraction wrapper (family: DL, nnU-Net based).
# Contract: run_hdbet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask in the same grid/orientation as the input.
# Human-trained model (MRI). Cross-species use is off-distribution.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: run_hdbet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT_MASK="$2"
DEVICE="cpu"
if [ "${3:-}" = "--gpu" ]; then
    DEVICE="cuda"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
VENV_PY="$M/envs/venvs/hdbet/bin/python"
HDBET="$M/envs/venvs/hdbet/bin/hd-bet"

if [ ! -f "$IN" ]; then
    echo "input not found: $IN" >&2
    exit 2
fi

# Resolve output to an absolute path so HD-BET writes where we expect.
OUT_DIR="$(cd "$(dirname "$OUT_MASK")" && pwd)"
OUT_MASK="$OUT_DIR/$(basename "$OUT_MASK")"

# Isolated temp workspace for HD-BET intermediate files.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
TMP_OUT="$WORK/hdbet_out.nii.gz"
# HD-BET writes the mask to <out>[:-7]_bet.nii.gz when --save_bet_mask is set.
TMP_MASK="$WORK/hdbet_out_bet.nii.gz"

# On CPU we disable test-time augmentation (recommended, ~8x faster).
# On GPU we keep TTA for best quality.
TTA_FLAG=""
if [ "$DEVICE" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
    TTA_FLAG="--disable_tta"
fi

# Run HD-BET: produce only the brain mask (no skull-stripped image).
"$HDBET" -i "$IN" -o "$TMP_OUT" -device "$DEVICE" --save_bet_mask --no_bet_image $TTA_FLAG

if [ ! -f "$TMP_MASK" ]; then
    echo "HD-BET did not produce a mask at $TMP_MASK" >&2
    exit 1
fi

# Binarize (0/1), preserve the input grid/orientation, cast to uint8.
"$VENV_PY" - "$TMP_MASK" "$OUT_MASK" <<'PY'
import sys
import numpy as np
import nibabel as nib

src, dst = sys.argv[1], sys.argv[2]
img = nib.load(src)
data = (np.asanyarray(img.dataobj) > 0.5).astype(np.uint8)
out = nib.Nifti1Image(data, img.affine, img.header)
out.set_data_dtype(np.uint8)
nib.save(out, dst)
if int(data.sum()) == 0:
    sys.exit("ERROR: produced mask is empty")
PY

echo "wrote binary brain mask: $OUT_MASK"
exit 0
