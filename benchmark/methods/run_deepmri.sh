#!/bin/bash
# Trimmed OOD (fast-skip): Deep-MRI hangs on large-volume animals (pig/rabbit/dog),
# burning the full per-orientation timeout. Keep rat (works). Recorded as not-applicable.
# Guard scoped to what is EVIDENCED. dog completes a full 73-orientation battery
# (raw/deepmri__czeibert_ind_ca.csv: 73/73 ok, Dice 0.698) so guarding it was over-broad
# and silently discarded a real result. Only pig is evidenced to hang (every orientation
# hit the wall-clock on the 256x288x288 volume).
case "${BEX_SPECIES:-}" in pig) echo "not applicable: deepmri hangs on the large pig volume (trimmed)" >&2; exit 3;; esac
# Deep-MRI-BrainExtraction (Kleesiek and Urban et al, NeuroImage 2016).
# Theano 3D CNN skull-stripping, original Python 2.7 code. We run it from an
# isolated Python 2.7 conda env (Theano 1.0.5, CPU) created in the sbatch SETUP.
# The pretrained CNN ships inside the repo (OASIS_ISBR_LPBA40 .save, a Py2 pickle).
# The predictor saves a nifti mask in the same affine/header as the input, so
# grid and orientation are preserved. We then binarize to a strict 0/1 uint8 mask.
# Usage: run_deepmri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -eo pipefail

IN="$1"
OUT="$2"
if [ -z "$IN" ] || [ -z "$OUT" ]; then
  echo "usage: run_deepmri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
  exit 2
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/venvs/deepmri/bin/python"
REPO="$M/envs/repos/Deep_MRI_brain_extraction"
MODEL="$REPO/OASIS_ISBR_LPBA40__trained_CNN.save"

if [ ! -x "$PY" ]; then
  echo "deepmri python env not found at $PY (SETUP must create it)" >&2
  exit 3
fi
if [ ! -f "$MODEL" ]; then
  echo "trained CNN save not found at $MODEL" >&2
  exit 3
fi

# CPU-only Theano unless --gpu explicitly requested (the old Theano GPU backend
# is not viable on modern CUDA, so we default to CPU which the code supports).
if [ "${3:-}" = "--gpu" ]; then
  export THEANO_FLAGS="floatX=float32,device=cpu"
else
  export CUDA_VISIBLE_DEVICES=""
  export THEANO_FLAGS="floatX=float32,device=cpu"
fi

# The code imports matplotlib.pyplot at module load; force a headless backend.
export MPLBACKEND=Agg

TMP="$(mktemp -d)"
trap "rm -rf $TMP" EXIT

# Copy repo to a writable working dir so we can compile and write a theanorc
# without touching the shared repo, and run from inside it (relative imports).
WORK="$TMP/repo"
cp -r "$REPO" "$WORK"

mkdir -p "$TMP/theano_compile"
# Use a complete system g++ toolchain for Theano C compilation. The conda
# gcc_linux-64 driver lacks cc1plus, so prefer the Cray/system g++ which is a
# full toolchain. Fall back to any g++ on PATH, else pure-Python Theano.
GXX_BIN=""
for cand in /opt/cray/pe/gcc/12.2.0/bin/g++ "$(command -v g++ 2>/dev/null)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then GXX_BIN="$cand"; break; fi
done
if [ -n "$GXX_BIN" ]; then
  export THEANO_FLAGS="$THEANO_FLAGS,base_compiledir=$TMP/theano_compile,cxx=$GXX_BIN"
else
  export THEANO_FLAGS="$THEANO_FLAGS,base_compiledir=$TMP/theano_compile,cxx="
fi

OUTDIR="$TMP/pred"
mkdir -p "$OUTDIR"

# Copy the input to a plain name so the output filename is deterministic.
cp "$IN" "$TMP/input.nii.gz"

# The predictor uses time.clock() and cPickle and implicit relative imports,
# all Python 2 only, so this must run under the Python 2.7 env.
cd "$WORK"
"$PY" deep3Dpredict.py \
  -data "$TMP/input.nii.gz" \
  -name "$MODEL" \
  -output "$OUTDIR" \
  -format nifti \
  -prob 0 \
  -cc 1

# Locate the produced mask (name pattern: prediction_input__test_mask.nii.gz).
MASK="$(ls "$OUTDIR"/*_mask.nii.gz 2>/dev/null | head -1 || true)"
if [ -z "$MASK" ]; then
  echo "predictor did not produce a *_mask.nii.gz in $OUTDIR" >&2
  ls -la "$OUTDIR" >&2
  exit 4
fi

# Binarize to strict 0/1 uint8 in the input grid using the Python 3 env
# (robust nibabel). The predictor already writes the input affine/header.
"$M/envs/conda/bex-dl/bin/python" - "$MASK" "$IN" "$OUT" << "PYEOF"
import sys
import numpy as np
import nibabel as nb
mask = nb.load(sys.argv[1])
src = nb.load(sys.argv[2])
data = (np.asanyarray(mask.dataobj) > 0.5).astype("uint8")
if data.shape != src.shape:
    raise SystemExit("mask shape %s != input shape %s" % (data.shape, src.shape))
hdr = src.header.copy()
hdr.set_data_dtype("uint8")
nb.Nifti1Image(data, src.affine, hdr).to_filename(sys.argv[3])
print("brain voxels:", int(data.sum()))
PYEOF

echo "Deep-MRI mask written to: $OUT"
