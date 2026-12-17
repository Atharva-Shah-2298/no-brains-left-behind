#!/bin/bash
# FSL bet4animal (cross-species) -> binary brain mask.
# Usage: run_fsl_bet4animal.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# bet4animal requires a compulsory species flag -z <label>. Smoke sample is macaque -> -z 2.
set -euo pipefail
IN="$1"; OUT="$2"
# Map the benchmark species to bet4animal's -z preset (per FSL bet4animal scale/radius):
#   0 Human  1 Chimp  2 Macaque  3 Marmoset  4 Night monkey  5 Rat  6 Mouse  7 Mini pig
# Rabbit and dog have no exact preset, so use the closest-size one and note it.
# -R (robust brain centre) is NOT recommended for small brains (marmoset/rat/mouse) per FSL.
case "${BEX_SPECIES:-macaque}" in
  macaque)  Z=2; ROBUST="-R" ;;
  pig)      Z=7; ROBUST="-R" ;;   # mini pig
  rat)      Z=5; ROBUST=""   ;;   # rat; -R hurts small brains
  mouse)    Z=6; ROBUST=""   ;;
  marmoset) Z=3; ROBUST=""   ;;
  rabbit)   Z=4; ROBUST="-R" ;;   # no exact preset; night monkey is the closest size
  dog)      Z=2; ROBUST="-R" ;;   # no exact preset; macaque is the closest size
  *)        Z=2; ROBUST="-R" ;;
esac
SPECIES="${BET4ANIMAL_SPECIES:-$Z}"   # explicit override still wins

module load fsl/6.0.7.18 >/dev/null 2>&1 || true

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# Reorient to standard space so AC-PC is parallel to Y-axis (recommended by bet4animal).
fslreorient2std "$IN" "$TMP/in_std" || cp "$IN" "$TMP/in_std.nii.gz"

# Run bet4animal: -z species preset, optional -R, -m produce mask, -n skip brain volume.
bet4animal "$TMP/in_std" "$TMP/b" -z "$SPECIES" $ROBUST -m -n

# bet4animal masks the reoriented image. Resample mask back onto the ORIGINAL input grid
# with nearest-neighbour so output matches input orientation/grid exactly, then binarize.
flirt -in "$TMP/b_mask" -ref "$IN" -applyxfm -usesqform -interp nearestneighbour -out "$TMP/mask_orig"
fslmaths "$TMP/mask_orig" -bin "$OUT" -odt char
