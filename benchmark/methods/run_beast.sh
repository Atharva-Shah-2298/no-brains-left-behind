#!/usr/bin/env bash
# BEaST (mincbeast) brain extraction wrapper.
# Contract: run_beast.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a BINARY (0/1) brain mask in the same grid/orientation as the input.
#
# BEaST is a human ICBM152-stereotaxic, patch-based template method (no macaque
# library exists). Pipeline: FLIRT the input into the beast-library 1mm template
# space, clean the volume to float32 (the experimental niftiio backend segfaults
# on int16 input), run our NIfTI-built mincbeast, then invert the affine to bring
# the mask back to the native grid.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: run_beast.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT_MASK="$2"

M="/N/scratch/atsubhas/brain-extraction-methods"
BEASTENV="$M/envs/beast"
BEAST_BIN="$BEASTENV/bin/mincbeast"
LIBDIR="$BEASTENV/beast-library-1.1-nii"
REF1MM="$LIBDIR/ref_1mm.nii"
PY="$M/envs/conda/bex-dl/bin/python"

if [ ! -f "$IN" ]; then echo "input not found: $IN" >&2; exit 2; fi
if [ ! -x "$BEAST_BIN" ]; then echo "mincbeast not built: $BEAST_BIN" >&2; exit 3; fi
if [ ! -f "$REF1MM" ]; then echo "library reference missing: $REF1MM" >&2; exit 3; fi

module load fsl/6.0.7.18 2>/dev/null || true
export FSLOUTPUTTYPE=NIFTI_GZ

OUT_DIR="$(cd "$(dirname "$OUT_MASK")" && pwd)"
OUT_MASK="$OUT_DIR/$(basename "$OUT_MASK")"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# 1. Affine-register input into library stereotaxic space (1mm reference grid).
flirt -in "$IN" -ref "$REF1MM" -omat "$WORK/in2stx.mat" \
      -out "$WORK/in_stx.nii.gz" -dof 12 -interp trilinear

# 2. Rewrite onto the library grid as float32 with a clean header, intensity-
#    normalized to 0..100 like the ICBM stx images (beast is intensity-based).
#    This clears the int16/qform segfault in the experimental niftiio reader.
"$PY" - "$WORK/in_stx.nii.gz" "$LIBDIR/ICBM_pol/stx/1mm/00100.nii" "$WORK/in_clean.nii" <<'PYEOF'
import sys, numpy as np, nibabel as nib
src, ref, dst = sys.argv[1], sys.argv[2], sys.argv[3]
r = nib.load(ref)
d = np.asanyarray(nib.load(src).dataobj).astype(np.float32)
d[d < 0] = 0
pos = d[d > 0]
p = np.percentile(pos, 99.5) if pos.size else 1.0
d = np.clip(d / p, 0, 1) * 100.0
out = nib.Nifti1Image(d.astype(np.float32), r.affine, r.header)
out.header.set_data_dtype(np.float32)
nib.save(out, dst)
PYEOF

# 4. Run mincbeast at a single coarse scale (voxel_size 4). Multiscale
#    propagation to 2mm/1mm never converges on inputs whose patches poorly match
#    the human library (e.g. cross-species), thrashing the re-selection loop for
#    tens of thousands of voxels; a single 4mm scale is bounded and terminates.
#    Pass margin/intersection masks explicitly as our NIfTI copies (mincbeast.c
#    hardcodes the *.mnc default names, which the niftiio backend rejects).
"$BEAST_BIN" "$LIBDIR" "$WORK/in_clean.nii" "$WORK/mask_stx.nii" \
    -voxel_size 4 -patch_size 1 -search_area 2 -threshold 0.70 -selection_num 20 \
    -mask "$LIBDIR/margin_mask.nii" -positive "$LIBDIR/intersection_mask.nii" \
    -fill -median -same_res -clobber || { echo "mincbeast failed" >&2; exit 4; }

if [ ! -f "$WORK/mask_stx.nii" ] && [ -f "$WORK/mask_stx.nii.gz" ]; then
    gunzip -c "$WORK/mask_stx.nii.gz" > "$WORK/mask_stx.nii"
fi

# 5. Invert the affine and resample the stx mask back to native input grid.
convert_xfm -omat "$WORK/stx2in.mat" -inverse "$WORK/in2stx.mat"
flirt -in "$WORK/mask_stx.nii" -ref "$IN" -applyxfm -init "$WORK/stx2in.mat" \
      -interp nearestneighbour -out "$WORK/mask_native.nii.gz"

# 6. Binarize (0/1) into requested output.
fslmaths "$WORK/mask_native.nii.gz" -bin "$OUT_MASK"
echo "BEaST mask written: $OUT_MASK"
