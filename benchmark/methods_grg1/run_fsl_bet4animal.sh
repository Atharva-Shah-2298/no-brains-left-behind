#!/bin/bash
# FSL bet4animal (Hayashi & Smith, FSL >= 6.0.7) -> binary brain mask on the input grid. CPU only.
# Usage: run_fsl_bet4animal.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Species preset = compulsory -z label from `bet4animal` help:
#   0 Human 1 Chimp 2 Macaque 3 Marmoset 4 Night monkey 5 Rat 6 Mouse 7 Mini pig.
# Rabbit and dog have no preset: closest brain size as in the BR200 reference wrapper
#   (rabbit ~10 mL -> 4 night monkey (~10-13 mL); dog ~70-100 mL -> 2 macaque).
# -R (robust centre) follows the reference wrapper; it is dropped for marmoset/rat/mouse because the
# help says "-R and -B are not usually recommended for small brains such as marmoset, rat and mouse".
# bet4animal needs standard orientation (help: "input volume needs to be reoriented in standard space
# (e.g., using fslreorient2std)"): we fslreorient2std, run, and bex_finalize maps the mask back to the input
# voxel order exactly (pure axis permutation/flip, no resampling).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"; bex_fsl
IN="$1"; OUT="$2"
bex_need "$FSLDIR/bin/bet4animal" "$FSLDIR/bin/bet2"
case "$BEX_SPECIES" in
  human)    Z=0; ROBUST="-R" ;;
  macaque)  Z=2; ROBUST="-R" ;;
  marmoset) Z=3; ROBUST=""   ;;
  rat)      Z=5; ROBUST=""   ;;
  mouse)    Z=6; ROBUST=""   ;;
  pig)      Z=7; ROBUST="-R" ;;
  rabbit)   Z=4; ROBUST="-R" ;;
  dog)      Z=2; ROBUST="-R" ;;
  *)        bex_infra "unknown BEX_SPECIES=$BEX_SPECIES" ;;
esac
bex_prov fsl_bet4animal cpu "fsl_bet2=$(ls "$FSLDIR/conda-meta" | sed -n 's/^fsl-bet2-\([^-]*\)-.*/\1/p')" "z=$Z" "robust=${ROBUST:-no}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
fslreorient2std "$IN" "$TMP/in_std"
bet4animal "$TMP/in_std" "$TMP/b" -z "$Z" $ROBUST -m -n
bex_finalize "$TMP/b_mask.nii.gz" "$IN" "$OUT"
