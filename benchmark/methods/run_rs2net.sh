#!/usr/bin/env bash
case "${BEX_SPECIES:-}" in pig|dog) echo "not applicable: rodent-only (rat/rabbit) nnU-Net: empty mask on non-rodent (audit: pred_vox=0 all subjects)" >&2; exit 3;; esac
# RS2-Net (RSS-Net) rodent MRI skull stripping.
# Usage: run_rs2net.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain-mask NIfTI in the same grid/orientation as input.
#
# Method family: DL (nnU-Net + Swin-based RSSNet). Intended species: rodent (rat/mouse).
# Reference: Lin et al., RS2-Net, NeuroImage 2024.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 1
fi

IN_FILE="$1"
OUT_FILE="$2"
DEVICE="cpu"
if [ "${3:-}" = "--gpu" ]; then
    DEVICE="cuda"
fi

if [ ! -f "$IN_FILE" ]; then
    echo "ERROR: input not found: $IN_FILE" >&2
    exit 1
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
REPO="$M/envs/repos/Rodent-Skull-Stripping"
VENV_PY="$M/envs/venvs/rs2net/bin/python"
INFER="$M/methods/rs2net_infer.py"
MODEL="/N/scratch/atsubhas/brain-extraction-datasets/rat/RS2-Net/data_assets_gdrive/RS2_pretrained_model.pt"

# Isolate from the user-site (~/.local) packages, which shadow the venv with
# incompatible acvl_utils/batchgenerators/nnunet versions.
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO"

if [ "$DEVICE" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

"$VENV_PY" "$INFER" \
    --in_file "$IN_FILE" \
    --out_file "$OUT_FILE" \
    --model "$MODEL" \
    --repo "$REPO" \
    --device "$DEVICE"

if [ ! -f "$OUT_FILE" ]; then
    echo "ERROR: output mask not written: $OUT_FILE" >&2
    exit 1
fi

echo "Wrote binary brain mask: $OUT_FILE"
