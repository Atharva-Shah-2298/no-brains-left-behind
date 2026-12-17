#!/bin/bash
# atlasBREX: template/atlas-derived brain extraction for animal MRI (cross-species).
# Registers a whole-head species template (-nb) + its brain-extracted counterpart
# (-b) to the target volume (FNIRT by default), warps the atlas brain mask into
# native space. Requires FSL (mandatory). ANTs optional (only for -reg 2/3 SyN).
# Template pair is selected by BEX_SPECIES (macaque|rat); pig has NO whole-head
# template in the benchmark atlases (Illinois 4wk/12wk and Conrad piglet are all
# brain-only/skull-stripped averages), so this method is excluded for pig.
# Explicit overrides win over the species default:
#   BEX_ATLASBREX_NB=head_template.nii.gz  BEX_ATLASBREX_B=brain_template.nii.gz
# Usage: run_atlasbrex.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask in the SAME grid/orientation as input; exit 0 on success.
set -euo pipefail
IN="$1"; OUT="$2"

M=/N/scratch/atsubhas/brain-extraction-methods
ABREX="$M/envs/repos/atlasBREX/atlasBREX.sh"

# FSL is mandatory for atlasBREX (BET, FLIRT, FNIRT, fslmaths).
module load fsl/6.0.7.18 >/dev/null 2>&1 || true
# ANTs 2.5.0 binaries (used only if SyN reg is requested) need newer libstdc++.
module load gcc-native/14.2 >/dev/null 2>&1 || true
module load ants/2.5.0 >/dev/null 2>&1 || true

if [ -z "${FSLDIR:-}" ]; then
  echo "ERROR: FSLDIR not set; FSL module did not load" >&2; exit 1
fi
export FSLOUTPUTTYPE=NIFTI_GZ

if [ ! -f "$ABREX" ]; then
  echo "ERROR: atlasBREX.sh not found: $ABREX" >&2; exit 1
fi

# Species-keyed template pair: -nb whole-head (skull-on), -b brain-extracted.
NMT_DIR="/N/scratch/atsubhas/brain-extraction-datasets/macaque/NMT_v2/extracted_sym/NMT_v2.0_sym/NMT_v2.0_sym"
RAT_DIR="/N/scratch/atsubhas/brain-extraction-methods/weights/templates/rat"
: "${BEX_SPECIES:=macaque}"
case "$BEX_SPECIES" in
  macaque)
    : "${BEX_ATLASBREX_NB:=$NMT_DIR/NMT_v2.0_sym.nii.gz}"
    : "${BEX_ATLASBREX_B:=$NMT_DIR/NMT_v2.0_sym_SS.nii.gz}"
    ;;
  rat)
    # SIGMA v2.0 in-vivo: rat_head = whole-head, rat_brain = head*brainmask (BE).
    # _n = intensity-normalized to 0..1000; raw SIGMA max ~1.4e6 breaks FNIRT's
    # intensity model (0-CPU stall). Normalized lets FNIRT compute.
    : "${BEX_ATLASBREX_NB:=$RAT_DIR/rat_head_n.nii.gz}"
    : "${BEX_ATLASBREX_B:=$RAT_DIR/rat_brain_n.nii.gz}"
    ;;
  pig)
    echo "SKIP: atlasBREX excluded for pig: no whole-head (skull-on) pig template" >&2
    echo "      exists (Illinois/Conrad atlases are brain-only averages)." >&2
    exit 3
    ;;
  *)
    if [ -z "${BEX_ATLASBREX_NB:-}" ] || [ -z "${BEX_ATLASBREX_B:-}" ]; then
      echo "SKIP: no whole-head template configured for BEX_SPECIES='$BEX_SPECIES'" >&2
      echo "      set BEX_ATLASBREX_NB and BEX_ATLASBREX_B to run anyway." >&2
      exit 3
    fi
    ;;
esac

for f in "$BEX_ATLASBREX_NB" "$BEX_ATLASBREX_B"; do
  if [ ! -f "$f" ]; then echo "ERROR: template not found: $f" >&2; exit 1; fi
done

# Isolated work dir. atlasBREX writes all outputs next to the target volume in CWD.
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cp -f "$BEX_ATLASBREX_NB" "$TMP/nb.nii.gz"
cp -f "$BEX_ATLASBREX_B"  "$TMP/b.nii.gz"
cp -f "$IN"              "$TMP/target.nii.gz"
cp -f "$ABREX"           "$TMP/atlasBREX.sh"

cd "$TMP"
# -f 0.5 : numeric fractional intensity => non-interactive (no fsleyes/pilot prompt).
# -reg 1 : FNIRT with membrane-energy regularization (FSL-only path, no ANTs needed).
# -msk b,0.5,0,0 : fslmaths binarize atlas mask at 0.5, no erosion/dilation.
# -w 5,5,5 : FNIRT warp resolution.
# yes '' feeds newlines to satisfy any residual prompt safeguard.
yes '' | bash atlasBREX.sh -b b.nii.gz -nb nb.nii.gz -h target.nii.gz \
  -f 0.5 -reg 1 -w 5,5,5 -msk b,0.5,0,0 || true

# Primary product is target_brain.nii.gz (brain-extracted IMAGE). The intermediate
# binary mask is target*_msk.nii.gz. Prefer the explicit binary mask if present.
MASK=""
if ls target*_msk.nii.gz >/dev/null 2>&1; then
  MASK="$(ls -1 target*_msk.nii.gz | head -1)"
fi

if [ -n "$MASK" ] && [ -f "$MASK" ]; then
  # Binarize (nonzero -> 1) and force native geometry.
  "$FSLDIR/bin/fslmaths" "$MASK" -bin "$TMP/finalmask.nii.gz"
elif [ -f target_brain.nii.gz ]; then
  # Derive mask from the brain-extracted image: any nonzero voxel is brain.
  "$FSLDIR/bin/fslmaths" target_brain.nii.gz -abs -bin "$TMP/finalmask.nii.gz"
else
  echo "ERROR: atlasBREX produced no _brain / _msk output" >&2
  ls -la "$TMP" >&2
  exit 1
fi

# Guarantee identical grid/orientation to the input.
"$FSLDIR/bin/fslcpgeom" "$TMP/target.nii.gz" "$TMP/finalmask.nii.gz"
cp -f "$TMP/finalmask.nii.gz" "$OUT"

VOX=$("$FSLDIR/bin/fslstats" "$OUT" -V | awk '{print $1}')
if [ "${VOX:-0}" -eq 0 ]; then
  echo "ERROR: output mask is empty" >&2; exit 1
fi
echo "atlasBREX mask voxels: $VOX"
exit 0
