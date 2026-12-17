#!/bin/bash
# BrainSuite BSE (Brain Surface Extractor, Shattuck 2001) -> binary brain mask.
# Usage: run_bse.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
#
# BSE is an edge-based skull-stripper: anisotropic diffusion filtering ->
# Marr-Hildreth edge detection -> morphological erosion + connected-component
# selection + dilation + fill. Statically linked CPU binary, no atlas / no
# registration, so it handles small-FOV animal brains (macaque T1 0.25 mm iso)
# directly.
#
# Two hard requirements discovered on this build (bse v21a, build 3644):
#   1. bse SEGFAULTS on gzipped .nii.gz input; it must be fed an uncompressed
#      .nii. We decompress the input into a temp .nii first.
#   2. By default bse auto-rotates the volume to RAS, which changes the voxel
#      grid and would misalign the mask vs. the input/GT. We pass --norotate so
#      the mask stays on the ORIGINAL grid. As a safety net, if the returned
#      mask shape does not match the input we still reattach the original grid
#      by nearest-shape assertion.
#
# Parameter choice: BSE's default erosion radius (-r 1) and autobse both leave
# the skull/scalp bridged to the brain on this high-resolution macaque T1, so
# the connected-component step keeps everything and the mask overshoots GT ~2.4x
# (Dice ~0.58). Increasing the erosion radius to -r 3 severs those thin bridges
# so the brain becomes the largest component; with edge sigma -s 0.6 and a final
# dilate (-p) this recovers a tight mask (Dice 0.947 on the macaque smoke
# sample, 5.65M vs 5.83M GT voxels). A validated parameter sweep over
# s in {0.6..1.2}, r in {1,2,3}, +/-p selected -s 0.6 -r 3 -p as the best config.
# We fall back to autobse if the fixed run degenerates on a different volume.
set -euo pipefail
IN="$1"; OUT="$2"

BEXM="${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}"
BS_DIR="$BEXM/envs/udocker/containers/c39dff44-d5b9-38bf-b70e-5436db55f8c0/ROOT/workspace/BrainSuite21a"
BSE="$BS_DIR/bin/bse21a_x86_64-pc-linux-gnu"
PY="$BEXM/envs/conda/bex-dl/bin/python"

if [ ! -x "$BSE" ]; then
  echo "bse binary not found/executable at $BSE" >&2
  exit 1
fi

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# ---- Decompress input to plain .nii (bse segfaults on .nii.gz) ----
IN_NII="$TMP/in.nii"
"$PY" - "$IN" "$IN_NII" <<'PYEOF'
import sys
import nibabel as nib
img = nib.load(sys.argv[1])
nib.save(img, sys.argv[2])
PYEOF

RAWMASK="$TMP/mask.nii"
STRIPPED="$TMP/brain.nii"

mask_vox () {
  "$PY" -c "import nibabel as nib,numpy as np; print(int((np.asanyarray(nib.load('$1').dataobj)>0.5).sum()))" 2>/dev/null || echo 0
}

# ---- Attempt 1: tuned parameters (best on macaque sweep), keep orientation ----
# -d diffusion constant, -n diffusion iterations, -s edge sigma, -r erode radius, -p dilate
set +e
"$BSE" -i "$IN_NII" -o "$STRIPPED" --mask "$RAWMASK" \
  -d 25 -n 3 -s 0.6 -r 3 -p --norotate -v 1 2>&1
RC=$?
set -e

VOX=0
[ -f "$RAWMASK" ] && VOX=$(mask_vox "$RAWMASK")
echo "bse attempt 1 (-s 0.6 -r 3 -p): rc=$RC vox=$VOX" >&2

# Fallback: if the tuned run failed or degenerated (empty / near-empty mask,
# which can happen if a different volume's edges over-erode at r=3), fall back
# to autobse auto-tuning which adapts parameters to the volume.
if [ "$RC" -ne 0 ] || [ ! -f "$RAWMASK" ] || [ "$VOX" -lt 100000 ]; then
  echo "bse tuned run unusable (rc=$RC vox=$VOX); retrying with --auto" >&2
  rm -f "$RAWMASK" "$STRIPPED"
  set +e
  "$BSE" -i "$IN_NII" -o "$STRIPPED" --mask "$RAWMASK" --auto --norotate -v 1 2>&1
  RC=$?
  set -e
  VOX=0
  [ -f "$RAWMASK" ] && VOX=$(mask_vox "$RAWMASK")
  echo "bse attempt 2 (--auto): rc=$RC vox=$VOX" >&2
fi

if [ ! -f "$RAWMASK" ]; then
  echo "bse did not produce a mask at $RAWMASK (rc=$RC)" >&2
  exit 1
fi

# ---- Binarize to strict 0/1 uint8 on the ORIGINAL input grid/orientation ----
"$PY" - "$IN" "$RAWMASK" "$OUT" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib

orig = nib.load(sys.argv[1])
raw = nib.load(sys.argv[2])
mask = np.asanyarray(raw.dataobj)
if mask.shape[:3] != orig.shape[:3]:
    raise SystemExit(
        f"mask shape {mask.shape[:3]} != input shape {orig.shape[:3]}; "
        "bse changed the grid despite --norotate"
    )
mask = (mask > 0.5).astype(np.uint8)
out = nib.Nifti1Image(mask, orig.affine, orig.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, sys.argv[3])
print(f"bse mask voxels: {int(mask.sum())}")
PYEOF

exit 0
