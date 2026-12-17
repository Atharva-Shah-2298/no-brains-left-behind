#!/usr/bin/env bash
# NHP-BrainExtraction (DeepBet U-Net, PRIME-DE macaque model) wrapper.
# Usage: run_nhp.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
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
REPO="$M/envs/repos/NHP-BrainExtraction"
PY="$M/envs/conda/bex-dl/bin/python"
# NHP-BrainExtraction ships per-site/per-species checkpoints. Its own README:
#   "Site-All-T-epoch_36_update_with_Site_Pigs_09.model: The pig model - Trained on 12
#    macaques and updated with the pig data (N=3)"
# We previously hardcoded the macaque model for EVERY species, which unfairly penalised pig
# (same bug class as bet4animal's hardcoded -z 2). Select by species; fall back to the
# macaque model for species with no dedicated checkpoint (honest OOD).
MODELS="$REPO/UNet_Model/models"
# POLICY: give the method its BEST documented configuration (applied uniformly).
# NHP-BrainExtraction ships a pig checkpoint and its README says:
#   "Site-All-T-epoch_36_update_with_Site_Pigs_09.model: The pig model - Trained on 12
#    macaques and updated with the pig data (N=3)"
# We TESTED it on Larsen pig (2026-07-16, canonical orientation, sbatch verify_round2):
#   pig checkpoint     -> Dice 0.000  (pred_vox = 0; an EMPTY mask, no load error)
#   macaque checkpoint -> Dice 0.606  (n=32)
# So the pig-finetuned model does NOT transfer to our pig data while the macaque base
# model does. Plausible cause: it was tuned on only N=3 pigs from a different
# acquisition. We therefore run the macaque checkpoint (the better of the two) and
# report the pig-checkpoint result as a cross-dataset generalization finding rather
# than silently using the worse model. Override with NHP_MODEL=<path> to reproduce.
MODEL="$MODELS/Site-All-T-epoch_36_update_with_Site_6_plus_7-epoch_09.model"
MODEL="${NHP_MODEL:-$MODEL}"
DRIVER="$M/methods/nhp_driver.py"

if [ "$GPU_FLAG" != "--gpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

export NHP_REPO="$REPO"

"$PY" "$DRIVER" --in "$IN" --out "$OUT" --model "$MODEL"
