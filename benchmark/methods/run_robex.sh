#!/bin/bash
# ROBEX (Robust Brain Extraction, Iglesias et al. 2011) -> binary brain mask.
# Usage: run_robex.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
#
# ROBEX is a CPU-only precompiled binary that registers the input to an internal
# HUMAN atlas in world coordinates. Non-human / small-FOV volumes (e.g. a macaque
# T1 at 0.25 mm iso, ~64x78x50 mm) make the affine registration diverge with
# "Too many samples map outside moving image buffer". ROBEX has no species option.
#
# To keep ROBEX runnable on small-brain inputs we build a "human-scaled" copy of
# the input by inflating the voxel spacing (affine) so the brain occupies a
# roughly human-sized physical FOV, run ROBEX on that copy, then copy the mask
# voxel array back onto the ORIGINAL grid/affine (the voxel dims are unchanged,
# only the header spacing was scaled, so the mask array aligns 1:1). Output is
# binarized to strict 0/1 uint8 in the original input grid/orientation.
set -euo pipefail
IN="$1"; OUT="$2"

BEXM="${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}"
ROBEX_DIR="$BEXM/envs/bin/ROBEX"
PY="$BEXM/envs/conda/bex-dl/bin/python"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

SCALED_IN="$TMP/scaled_in.nii.gz"
STRIPPED="$TMP/stripped.nii.gz"
RAWMASK="$TMP/mask_raw.nii.gz"

run_robex () {
  local in="$1" stripped="$2" mask="$3"
  # runROBEX.sh inputFile strippedFile [outputMaskFile] [seed]; fixed seed 1.
  bash "$ROBEX_DIR/runROBEX.sh" "$in" "$stripped" "$mask" 1
}

# ---- Attempt 1: run ROBEX directly on the input (works for human-sized brains).
set +e
run_robex "$IN" "$STRIPPED" "$RAWMASK"
RC=$?
set -e

if [ "$RC" -ne 0 ] || [ ! -f "$RAWMASK" ]; then
  echo "ROBEX direct run failed (rc=$RC); retrying with human-scaled FOV..." >&2
  rm -f "$RAWMASK" "$STRIPPED"

  # Build human-scaled copy: inflate spacing so max FOV dim ~= 180 mm (human SI extent).
  "$PY" - "$IN" "$SCALED_IN" <<'PYEOF'
import sys
import numpy as np
import nibabel as nib

in_path, out_path = sys.argv[1], sys.argv[2]
img = nib.load(in_path)
data = np.asanyarray(img.dataobj)
zooms = np.array(img.header.get_zooms()[:3], dtype=float)
shape = np.array(img.shape[:3], dtype=float)
fov = shape * zooms
target_max_fov_mm = 180.0  # approx human superior-inferior extent
scale = target_max_fov_mm / float(fov.max())
# Only inflate (never shrink) so already-human inputs are untouched by this path.
scale = max(scale, 1.0)
new_zooms = zooms * scale
# Rebuild affine: keep direction cosines, rescale voxel-to-world by `scale`,
# and recentre the volume at the world origin so registration starts near the atlas.
R = img.affine[:3, :3].copy()
# Normalize columns to unit direction, then multiply by new spacing.
dircos = R / np.linalg.norm(R, axis=0, keepdims=True)
new_R = dircos * new_zooms
new_affine = np.eye(4)
new_affine[:3, :3] = new_R
center_vox = (shape - 1) / 2.0
new_affine[:3, 3] = -new_R.dot(center_vox)
out = nib.Nifti1Image(data, new_affine)
out.header.set_zooms(tuple(new_zooms) + tuple(img.header.get_zooms()[3:]))
nib.save(out, out_path)
print(f"human-scaled FOV: orig={np.round(fov,1)} mm scale={scale:.3f} new={np.round(shape*new_zooms,1)} mm")
PYEOF

  run_robex "$SCALED_IN" "$STRIPPED" "$RAWMASK"
fi

if [ ! -f "$RAWMASK" ]; then
  echo "ROBEX did not produce a mask at $RAWMASK" >&2
  exit 1
fi

# Binarize (0/1, uint8) and place the mask array back on the ORIGINAL input grid.
# The scaled copy kept identical voxel dimensions/order, so the array aligns 1:1
# with the original; we simply attach the original affine/header.
"$PY" - "$IN" "$RAWMASK" "$OUT" <<'PYEOF'
import sys
import nibabel as nib
import numpy as np

orig_path, raw_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
orig = nib.load(orig_path)
raw = nib.load(raw_path)
if raw.shape[:3] != orig.shape[:3]:
    raise SystemExit(f"mask shape {raw.shape} != input shape {orig.shape}")
mask = (np.asanyarray(raw.dataobj) > 0.5).astype(np.uint8)
out = nib.Nifti1Image(mask, orig.affine, orig.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, out_path)
print(f"robex mask voxels: {int(mask.sum())}")
PYEOF

exit 0
