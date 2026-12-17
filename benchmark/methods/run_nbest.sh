#!/usr/bin/env bash
# nBEST (non-human primates Brain Extraction and Segmentation Toolbox) wrapper.
# Family: deep learning (nnU-Net v1 fork with custom UNeXt axial-attention trainer,
# continual-learning across NHP species). Runs the brain-extraction step only.
# Usage: run_nbest.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask NIfTI in the same grid/orientation as the input.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"

M="/N/scratch/atsubhas/brain-extraction-methods"
PY="$M/envs/conda/bex-dl/bin/python"
UDOCKER="$M/envs/conda/bex-dl/bin/udocker"
CONTAINER="nbest_run"
export UDOCKER_DIR="$M/envs/udocker"

if [ ! -f "$IN" ]; then
    echo "ERROR: input not found: $IN" >&2
    exit 3
fi

# Per-run work dir on scratch (bind-mounted into the container).
WORK="$(mktemp -d "${TMPDIR:-/tmp}/nbest_XXXXXX")"
mkdir -p "$WORK/data" "$WORK/brain_mask"
trap 'rm -rf "$WORK"' EXIT

# nnU-Net v1 expects the _0000 modality suffix; output drops it.
cp "$IN" "$WORK/data/case_0000.nii.gz"

# Run the nBEST brain-extraction step inside the container.
# CUDA_VISIBLE_DEVICES is exported empty by the job -> CPU inference.
# PROOT_NO_SECCOMP works around the kernel ptrace/seccomp bug on BR200 compute nodes.
export PROOT_NO_SECCOMP=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
timeout 9000 "$UDOCKER" run \
    --env=PROOT_NO_SECCOMP=1 \
    --env=MKL_THREADING_LAYER=GNU \
    --env=MKL_SERVICE_FORCE_INTEL=1 \
    --env=RESULTS_FOLDER=/workspace/nnUNet_trained_models \
    --env=nnUNet_raw_data_base=/workspace/nnUNet_raw_data_base \
    --env=nnUNet_preprocessed=/workspace/nnUNet_preprocessed \
    --volume="$WORK:/workspace/job" \
    --workdir=/workspace/job \
    "$CONTAINER" \
    bash -lc 'nnUNet_predict -i data/ -o brain_mask/ -t 509 -m 3d_fullres -chk model_be -tr nnUNetTrainerV2_DA3_BN_UNeXt_axial_attn -f 1 -p nnUNetPlans_pretrained_IDENTIFIER'

# Locate the produced mask (predict drops the _0000 suffix).
RAW=""
for cand in "$WORK/brain_mask/case.nii.gz" "$WORK/brain_mask/case_0000.nii.gz"; do
    if [ -f "$cand" ]; then RAW="$cand"; break; fi
done
if [ -z "$RAW" ]; then
    RAW="$(find "$WORK/brain_mask" -name '*.nii.gz' | head -n1 || true)"
fi
if [ -z "$RAW" ] || [ ! -f "$RAW" ]; then
    echo "ERROR: nnU-Net produced no mask in $WORK/brain_mask" >&2
    ls -la "$WORK/brain_mask" >&2 || true
    exit 4
fi

# Binarize + keep largest connected component; write on the input grid.
"$PY" - "$IN" "$RAW" "$OUT" << 'PYEOF'
import sys
import numpy as np
import nibabel as nib
from scipy import ndimage

in_path, raw_path, out_path = sys.argv[1:4]

src = nib.load(in_path)
raw = nib.load(raw_path)

mask = np.asarray(raw.dataobj) > 0.5
if mask.shape != src.shape:
    raise SystemExit(
        "ERROR: mask shape %s != input shape %s" % (mask.shape, src.shape)
    )

# Largest connected component (nBEST keeps the biggest object).
if mask.any():
    labels, n = ndimage.label(mask)
    if n > 1:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        mask = labels == counts.argmax()

mask = mask.astype(np.uint8)
hdr = src.header.copy()
hdr.set_data_dtype(np.uint8)
nib.save(nib.Nifti1Image(mask, src.affine, hdr), out_path)
print("Mask voxels:", int(mask.sum()), "of", int(mask.size))
PYEOF

echo "nBEST wrapper done: $OUT"
