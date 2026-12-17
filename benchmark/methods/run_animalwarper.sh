#!/bin/bash
# AFNI @animal_warper macaque brain extraction -> binary mask.
# Usage: run_animalwarper.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Classical registration to NMT_v2 template; CPU only. No weights needed.
set -euo pipefail
IN="$1"; OUT="$2"

BEXM="${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}"
export PATH="$HOME/abin:$PATH"

# AFNI binaries need libXp.so.6, libgsl.so.0, libgslcblas.so.0 from the deps env.
AFNI_DEPS="${BEX_AFNI_DEPS:-$BEXM/envs/conda/afni-deps}"
if [ -d "$AFNI_DEPS/lib" ]; then
  export LD_LIBRARY_PATH="$AFNI_DEPS/lib:${LD_LIBRARY_PATH:-}"
fi

# NMT v2 sym macaque template + its brainmask (both in template space).
NMT_DIR="${BEX_NMT_DIR:-/N/scratch/atsubhas/brain-extraction-datasets/macaque/NMT_v2/extracted_sym/NMT_v2.0_sym/NMT_v2.0_sym}"
BASE="$NMT_DIR/NMT_v2.0_sym.nii.gz"
BRAINMASK="$NMT_DIR/NMT_v2.0_sym_brainmask.nii.gz"

if [ ! -f "$BASE" ] || [ ! -f "$BRAINMASK" ]; then
  echo "ERROR: NMT template or brainmask not found under $NMT_DIR" >&2
  exit 3
fi

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

OUTDIR="$TMP/aw"

# AW aligns on the SUBJECT grid. The NMT_v2 sym template and this macaque sample
# are both 0.25 mm (256x312x200), so 3dAllineate/3dQwarp run on a huge fine grid
# and the affine coarse pass alone takes >>1 h. Downsample BOTH the subject and
# the base template + brainmask to a coarser grid (default 0.5 mm) so the whole
# registration grid shrinks ~8x. The final native-space mask is resampled back
# onto the TRUE input grid at the end (see 3dresample -master "$IN" below), so
# the delivered mask is always in the exact input grid/orientation.
AW_RES="${BEX_AW_RES:-0.5}"
3dresample -dxyz "$AW_RES" "$AW_RES" "$AW_RES" -rmode Cubic \
  -input "$IN" -prefix "$TMP/subj.nii.gz" -overwrite
3dresample -dxyz "$AW_RES" "$AW_RES" "$AW_RES" -rmode Cubic \
  -input "$BASE" -prefix "$TMP/base_ds.nii.gz" -overwrite
3dresample -master "$TMP/base_ds.nii.gz" -rmode NN \
  -input "$BRAINMASK" -prefix "$TMP/brainmask_ds.nii.gz" -overwrite

# Run the warper. -no_surfaces avoids SUMA/OpenGL surface generation (headless).
@animal_warper \
  -input "$TMP/subj.nii.gz" \
  -base "$TMP/base_ds.nii.gz" \
  -skullstrip "$TMP/brainmask_ds.nii.gz" \
  -outdir "$OUTDIR" \
  -no_surfaces \
  -ok_to_exist

# Native-space input mask produced by AW: <prefix>_mask.nii.gz
MASK="$OUTDIR/subj_mask.nii.gz"
if [ ! -f "$MASK" ]; then
  # fall back to any *_mask in native space
  MASK="$(ls "$OUTDIR"/subj*_mask.nii.gz 2>/dev/null | head -1 || true)"
fi
if [ -z "${MASK:-}" ] || [ ! -f "$MASK" ]; then
  echo "ERROR: @animal_warper did not produce a native-space mask" >&2
  ls -la "$OUTDIR" >&2 || true
  exit 4
fi

# Resample the mask onto the EXACT input grid/orientation, then binarize (0/1).
3dresample -master "$IN" -rmode NN -input "$MASK" -prefix "$TMP/mask_ig.nii.gz" -overwrite
3dcalc -a "$TMP/mask_ig.nii.gz" -expr 'step(a)' -prefix "$OUT" -overwrite -datum byte

echo "animalwarper: wrote binary mask $OUT"
