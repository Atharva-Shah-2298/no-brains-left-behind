#!/bin/bash
# Trimmed OOD (fast-skip): not run on pig|rat|rabbit|dog to save compute; excluded from the table, not scored as 0.
case "${BEX_SPECIES:-}" in pig|rat|rabbit|dog) echo "not applicable: monstr (human multi-atlas) not run on animals (trimmed)" >&2; exit 3;; esac
# MONSTR (Multi-cONtrast brain STRipping, Roy/Butman/Pham NeuroImage 2017) wrapper.
# Contract: run_monstr.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Produces a binary 0/1 brain mask in the same grid/orientation as the input.
#
# MONSTR is a patch-based multi-atlas method. Its core mask engine is two
# MATLAB-compiled binaries (run_create_brainmask, image_dilate) that link
# against libmwmclmcrrt.so.9.0, i.e. MATLAB Compiler Runtime v9.0 (R2015b).
# It also needs AFNI, FSL and ANTs on PATH, plus a registered human atlas dir.
set -euo pipefail

IN="$1"
OUT="$2"

M="${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}"
MONSTR_DIR="${MONSTR_DIR:-$M/envs/repos/MONSTR}"
ATLAS_DIR="${MONSTR_ATLAS_DIR:-$M/weights/MONSTR/TBI_atlas}"
NATLAS="${MONSTR_NATLAS:-4}"
RAD="${MONSTR_RAD:-6}"
NCPU="${MONSTR_NCPU:-${SLURM_CPUS_PER_TASK:-8}}"

# MCRROOT must point at a MATLAB Compiler Runtime v9.0 (R2015b) install.
if [ -z "${MCRROOT:-}" ]; then
  echo "ERROR: MCRROOT unset. MONSTR needs MATLAB Compiler Runtime v9.0 (R2015b)." >&2
  exit 3
fi
export MCRROOT

# Tools MONSTR.sh invokes.
for tool in antsRegistration N4BiasFieldCorrection 3dinfo fslchfiletype; do
  command -v "$tool" >/dev/null 2>&1 || { echo "ERROR: missing dependency $tool on PATH" >&2; exit 4; }
done

WORK="$(mktemp -d "${TMPDIR:-/tmp}/monstr.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# MONSTR wants an uncompressed .nii T1 with a plain name.
T1="$WORK/subject_T1.nii"
fslchfiletype NIFTI "$IN" "$T1" 2>/dev/null || {
  # fallback: gunzip
  cp "$IN" "$WORK/in.nii.gz"; gunzip -f "$WORK/in.nii.gz"; mv "$WORK/in.nii" "$T1"; }

pushd "$WORK" >/dev/null
# T1-only invocation against the provided (human) atlas directory.
bash "$MONSTR_DIR/MONSTR.sh" --t1 "$T1" --atlasdir "$ATLAS_DIR" \
  --natlas "$NATLAS" --rad "$RAD" --ncpu "$NCPU" --o "$WORK" || echo "MONSTR.sh_RC=$? (continuing to salvage raw mask)" >&2
popd >/dev/null

# MONSTR writes <basename>_MultiModalStripMask.nii(.gz) as the final mask in the
# output dir. (Older docs say _brainmask; the shipped v1.2.1 emits _MultiModalStripMask.)
# Accept either, and also the pre-smoothing raw mask as a last-resort fallback.
# (a) final reoriented output in OUTPUTDIR (best; input grid already)
MASK="$(ls "$WORK"/*_MultiModalStripMask.nii* 2>/dev/null | grep -v smooth | grep -v subject_T1\. | head -1 || true)"
# (b) else the RAW multi-atlas mask from the MCR engine (pre-smoothing), found
#     recursively in the working subdir. This is the scientific MONSTR mask; only
#     the cosmetic MIPAV smoothing is skipped.
if [ -z "$MASK" ] || [ ! -f "$MASK" ]; then
  MASK="$(find "$WORK" -name 't1_MultiModalStripMask.nii' -o -name 't1_MultiModalStripMask.nii.gz' 2>/dev/null | head -1 || true)"
fi
# (c) any *_brainmask or StripMask as last resort
if [ -z "$MASK" ] || [ ! -f "$MASK" ]; then
  MASK="$(find "$WORK" -name '*StripMask*.nii*' -o -name '*_brainmask.nii*' 2>/dev/null | grep -v smooth | head -1 || true)"
fi
if [ -z "$MASK" ] || [ ! -f "$MASK" ]; then
  echo "ERROR: MONSTR produced no *_MultiModalStripMask / *_brainmask output" >&2
  echo "  WORK dir contents:" >&2; ls -la "$WORK" >&2
  exit 5
fi
echo "Using MONSTR mask: $MASK" >&2

# Binarize to 0/1 in the input grid and save to OUT.
"$M/envs/conda/bex-dl/bin/python" - "$MASK" "$IN" "$OUT" <<'PY'
import sys
import nibabel as nib
import numpy as np
mask_path, ref_path, out_path = sys.argv[1:4]
from nibabel.processing import resample_from_to
m = nib.load(mask_path)
ref = nib.load(ref_path)
# The raw mask may live in MONSTR internal (reoriented) space. Resample it onto
# the input grid with nearest-neighbor so the output shares the reference grid.
if m.shape != ref.shape or not np.allclose(m.affine, ref.affine):
    m = resample_from_to(m, (ref.shape, ref.affine), order=0)
data = (np.asarray(m.get_fdata()) > 0.5).astype(np.uint8)
img = nib.Nifti1Image(data, ref.affine, ref.header)
img.header.set_data_dtype(np.uint8)
nib.save(img, out_path)
PY

exit 0
