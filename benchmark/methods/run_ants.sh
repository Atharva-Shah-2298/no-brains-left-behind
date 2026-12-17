#!/bin/bash
# ANTs antsBrainExtraction (atlas/registration-based skull stripping).
# Cross-species: needs a species WHOLE-HEAD (skull-on) template + brain prob mask.
# Template pair is selected by BEX_SPECIES (macaque|rat); pig has NO whole-head
# template in the benchmark atlases (Illinois 4wk/12wk and Conrad piglet are all
# brain-only/skull-stripped averages), so this method is excluded for pig.
# Explicit overrides win over the species default:
#   BEX_ANTS_TEMPLATE=head_template.nii.gz  BEX_ANTS_PROBMASK=brain_prob.nii.gz
# Usage: run_ants.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask in the SAME grid/orientation as input.
set -euo pipefail
IN="$1"; OUT="$2"

# ANTs 2.5.0 binaries need a newer libstdc++ (GLIBCXX_3.4.32 / CXXABI_1.3.15).
# The login default PrgEnv-gnu (gcc 12.2.0) prepends an older Cray libstdc++ that
# shadows it; load gcc-native/14.2 so the newer libstdc++ resolves first.
module load gcc-native/14.2 >/dev/null 2>&1 || true
module load ants/2.5.0 >/dev/null 2>&1 || true

# Species-keyed WHOLE-HEAD template + brain mask. Registration-based extraction
# needs a skull-on template matching the subject's field of view.
NMT_DIR="/N/scratch/atsubhas/brain-extraction-datasets/macaque/NMT_v2/extracted_sym/NMT_v2.0_sym/NMT_v2.0_sym"
RAT_DIR="/N/scratch/atsubhas/brain-extraction-methods/weights/templates/rat"
: "${BEX_SPECIES:=macaque}"
case "$BEX_SPECIES" in
  macaque)
    : "${BEX_ANTS_TEMPLATE:=$NMT_DIR/NMT_v2.0_sym.nii.gz}"
    : "${BEX_ANTS_PROBMASK:=$NMT_DIR/NMT_v2.0_sym_brainmask.nii.gz}"
    ;;
  rat)
    # SIGMA v2.0 in-vivo anatomical template: genuine whole-head (skull, muscle,
    # eyes visible), 0.15 mm iso, matched brain mask in template space.
    # rat_head_n = intensity-normalized to 0..1000 (raw SIGMA max ~1.4e6 caused
    # antsBrainExtraction to badly under-segment: Dice 0.45 raw vs 0.93 normalized).
    : "${BEX_ANTS_TEMPLATE:=$RAT_DIR/rat_head_n.nii.gz}"
    : "${BEX_ANTS_PROBMASK:=$RAT_DIR/rat_brainmask.nii.gz}"
    ;;
  pig)
    echo "SKIP: antsBrainExtraction excluded for pig: no whole-head (skull-on) pig" >&2
    echo "      template exists (Illinois/Conrad atlases are brain-only averages)." >&2
    exit 3
    ;;
  *)
    if [ -z "${BEX_ANTS_TEMPLATE:-}" ] || [ -z "${BEX_ANTS_PROBMASK:-}" ]; then
      echo "SKIP: no whole-head template configured for BEX_SPECIES='$BEX_SPECIES'" >&2
      echo "      set BEX_ANTS_TEMPLATE and BEX_ANTS_PROBMASK to run anyway." >&2
      exit 3
    fi
    ;;
esac

if [ ! -f "$BEX_ANTS_TEMPLATE" ]; then
  echo "ERROR: template not found: $BEX_ANTS_TEMPLATE" >&2; exit 1
fi
if [ ! -f "$BEX_ANTS_PROBMASK" ]; then
  echo "ERROR: brain prob mask not found: $BEX_ANTS_PROBMASK" >&2; exit 1
fi

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# antsBrainExtraction.sh: register template -> subject, warp brain prob mask,
# threshold to a brain mask in the subject's native grid/orientation.
antsBrainExtraction.sh -d 3 -a "$IN" \
  -e "$BEX_ANTS_TEMPLATE" \
  -m "$BEX_ANTS_PROBMASK" \
  -o "$TMP/o_"

if [ ! -f "$TMP/o_BrainExtractionMask.nii.gz" ]; then
  echo "ERROR: antsBrainExtraction produced no mask" >&2; exit 1
fi

# Binarize (0/1) into the requested output path, native grid preserved.
ThresholdImage 3 "$TMP/o_BrainExtractionMask.nii.gz" "$OUT" 0.5 inf 1 0
exit 0
