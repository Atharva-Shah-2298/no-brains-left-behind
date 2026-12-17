#!/bin/bash
# Trimmed OOD (fast-skip): not run on pig|rabbit|dog to save compute; excluded from the table, not scored as 0.
case "${BEX_SPECIES:-}" in pig|rabbit|dog) echo "not applicable: mouse-only method on non-rodent (trimmed)" >&2; exit 3;; esac
# SPMMouse (SPM8 unified segmentation, animal regtype) brain extraction wrapper.
# Usage: run_spmmouse.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as input.
set -euo pipefail

IN="$1"
OUT="$2"

M="${BEXM:-/N/scratch/atsubhas/brain-extraction-methods}"
SPM8DIR="$M/envs/repos/spm8"
SMDIR="$M/envs/repos/spmmouse"
DRIVER="$M/methods/spmmouse_seg.m"
PY="$M/envs/conda/bex-dl/bin/python"

module load matlab/2025a 2>/dev/null || true
MATLAB_BIN="$(command -v matlab || true)"
if [ -z "$MATLAB_BIN" ]; then
    echo "ERROR: matlab not on PATH after module load" >&2
    exit 3
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/spmmouse.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

# SPM8 old code prefers uncompressed .nii; decompress input into workdir.
# Recenter the world origin to the volume center so the brain sits near world 0,
# matching the SPMMouse TPM frame (which is centered on the origin). Without this,
# the animal affine registration in spm_maff diverges to NaN. This mirrors the
# GUI "initial manual registration" step. Voxel grid is unchanged, so the output
# mask lines up voxel-for-voxel with the original input.
IN_NII="$WORK/in.nii"
$PY - "$IN" "$IN_NII" << 'PYEOF'
import sys, numpy as np, nibabel as nib
img = nib.load(sys.argv[1])
data = img.get_fdata(dtype='float32')
zooms = np.asarray(img.header.get_zooms()[:3], dtype=float)
dim = np.asarray(data.shape[:3], dtype=float)
# Clean diagonal voxel-to-world with origin at image center voxel.
aff = np.eye(4)
aff[0, 0] = zooms[0]; aff[1, 1] = zooms[1]; aff[2, 2] = zooms[2]
aff[:3, 3] = -zooms * (dim - 1) / 2.0
out = nib.Nifti1Image(data, aff)
out.header.set_data_dtype(np.float32)
nib.save(out, sys.argv[2])
print('recentered affine origin ->', np.round(aff[:3, 3], 3).tolist())
PYEOF

OUT_NII="$WORK/out_mask.nii"

# Run headless MATLAB driver.
matlab -nodisplay -nosplash -nodesktop -batch \
  "try, addpath('$M/methods'); spmmouse_seg('$IN_NII','$OUT_NII','$SPM8DIR','$SMDIR'); catch e, fprintf(2,'MATLAB_ERR: %s\n', getReport(e)); exit(4); end; exit(0)"

if [ ! -f "$OUT_NII" ]; then
    echo "ERROR: mask not produced by MATLAB" >&2
    exit 5
fi

# Resample/binarize mask onto the ORIGINAL input grid and compress, guaranteeing 0/1.
$PY - "$OUT_NII" "$IN" "$OUT" << 'PYEOF'
import sys, numpy as np, nibabel as nib
m = nib.load(sys.argv[1])
ref = nib.load(sys.argv[2])
md = np.asarray(m.get_fdata()) > 0.5
# spm wrote in the same grid as the (decompressed) input, so shapes match ref.
if md.shape != ref.shape:
    from nibabel.processing import resample_from_to
    md = resample_from_to(nib.Nifti1Image(md.astype('float32'), m.affine, m.header),
                          (ref.shape, ref.affine), order=0).get_fdata() > 0.5
out = nib.Nifti1Image(md.astype(np.uint8), ref.affine, ref.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, sys.argv[3])
print("mask voxels:", int(md.sum()))
PYEOF

echo "SPMMouse mask written: $OUT"
exit 0
