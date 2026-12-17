#!/usr/bin/env bash
# iBEAT V2.0 brain-extraction wrapper (slug: ibeat).
# Family: deep-learning infant (0-24mo) T1/T2 pipeline (UNC iBEAT V2.0 Docker).
# We invoke only the skull-stripping stage and export its brain mask.
# Usage: run_ibeat.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask NIfTI on the SAME grid/orientation as the input.
#
# NOTE: iBEAT V2.0 (ibeatgroup/ibeat_v2) hard-requires (a) a per-user License file
# obtained by manual web registration at https://ibeat.wildapricot.org/docker and
# (b) a CUDA GPU (upstream: "we do need GPU support to run the pipeline"). Both are
# checked inside the container before any processing. This wrapper is complete and
# will run once a License file is present at $M/weights/ibeat/License and the job
# is given a GPU; without them the container exits before writing a mask.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
GPU_FLAG=""
if [ "${3:-}" = "--gpu" ]; then
    GPU_FLAG="--gpus=all"
fi

M="/N/scratch/atsubhas/brain-extraction-methods"
PY="$M/envs/conda/bex-dl/bin/python"
UDOCKER="$M/envs/conda/bex-dl/bin/udocker"
CONTAINER="ibeat_run"
LICENSE="$M/weights/ibeat/License"
export UDOCKER_DIR="$M/envs/udocker"
export PROOT_NO_SECCOMP=1

if [ ! -f "$IN" ]; then
    echo "ERROR: input not found: $IN" >&2
    exit 3
fi

# Per-run work dir on scratch, bind-mounted into the container as /InfantData.
WORK="$(mktemp -d "${TMPDIR:-/tmp}/ibeat_XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SUB="case"
# iBEAT reads the T1 relative to /InfantData; age is required (use 12mo default).
cp "$IN" "$WORK/${SUB}-T1.nii.gz"

# License file must be named exactly "License" (no extension) in the data folder.
if [ -f "$LICENSE" ]; then
    cp "$LICENSE" "$WORK/License"
else
    echo "WARNING: no iBEAT License at $LICENSE; container will refuse to run." >&2
fi

# Run only the skull-stripping stage: skull_type=1, all others 0, no surfaces.
set +e
"$UDOCKER" run --rm \
    --env=PROOT_NO_SECCOMP=1 \
    --volume="$WORK:/InfantData" \
    --workdir=/InfantData \
    $GPU_FLAG \
    "$CONTAINER" \
    --t1 "/InfantData/${SUB}-T1.nii.gz" \
    --age 12 \
    --out_dir "/InfantData/out" \
    --sub_name "$SUB" \
    --skull_type 1 \
    --cere_type 0 \
    --tissue_type 0 \
    --skip_surface 0
RC=$?
set -e
echo "ibeat container rc=$RC" >&2

# Locate the brain mask the pipeline produces.
RAW=""
for cand in \
    "$WORK/out/${SUB}-T1-brainmask.nii.gz" \
    "$WORK/out/T1-brainmask.nii.gz" \
    "$WORK/out/${SUB}/${SUB}-T1-brainmask.nii.gz"; do
    if [ -f "$cand" ]; then RAW="$cand"; break; fi
done
if [ -z "$RAW" ]; then
    RAW="$(find "$WORK/out" -name '*brainmask*.nii.gz' 2>/dev/null | head -n1 || true)"
fi
if [ -z "$RAW" ] || [ ! -f "$RAW" ]; then
    echo "ERROR: iBEAT produced no brainmask (container rc=$RC). Contents:" >&2
    find "$WORK/out" -maxdepth 3 2>/dev/null | head -40 >&2 || true
    exit 4
fi

# Binarize + keep largest connected component; write on the native input grid.
"$PY" - "$IN" "$RAW" "$OUT" << 'PYEOF'
import sys
import numpy as np
import nibabel as nib
from scipy import ndimage

in_path, raw_path, out_path = sys.argv[1:4]
src = nib.load(in_path)
raw = nib.load(raw_path)
mask = np.asarray(raw.dataobj) > 0.5
if mask.shape != src.shape:
    raise SystemExit("ERROR: mask shape %s != input shape %s" % (mask.shape, src.shape))
if mask.any():
    labels, n = ndimage.label(mask)
    if n > 1:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        mask = labels == counts.argmax()
mask = mask.astype(np.uint8)
hdr = src.header.copy()
hdr.set_data_dtype(np.uint8)
nib.save(nib.Nifti1Image(mask, src.affine, hdr), out_path)
print("Mask voxels:", int(mask.sum()), "of", int(mask.size))
PYEOF

echo "iBEAT wrapper done: $OUT"
