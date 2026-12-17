#!/bin/bash
# Deep MRI brain extraction (Kleesiek & Urban et al. 2016 NeuroImage 129:460; github.com/GUR9000/
# Deep_MRI_brain_extraction @714dac1, MIT). 3D CNN in Theano/Python 2.7 with the shipped pretrained net
# OASIS_ISBR_LPBA40__trained_CNN.save (human, multi-contrast-capable). Runs deep3Dpredict.py with its
# defaults (gridsize 32, connected-component filtering on, per-volume standardisation inside the tool).
# Theano's old CUDA backend does not support current GPUs/CUDA, so it always runs on CPU (MKL BLAS).
# deep3Dpredict saves the mask voxel array with an identity affine: the input header is restored
# before finalize (array order is the input's). No species option (human tool).
# Usage: run_deepmri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
E="$BEXM/envs/bex-deepmri"; PY="$E/bin/python"; REPO="$BEXM/repos/Deep_MRI_brain_extraction"
MODEL="$REPO/OASIS_ISBR_LPBA40__trained_CNN.save"
bex_need "$PY" "$MODEL" "$REPO/deep3Dpredict.py" "$IN"
TMP="$(mktemp -d /tmp/deepmri_XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg HOME="$TMP"
export THEANO_FLAGS="device=cpu,floatX=float32,cxx=/usr/bin/g++,base_compiledir=$TMP/theano,openmp=True,blas.ldflags=-L$E/lib -lmkl_rt"
export LD_LIBRARY_PATH="$E/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cp "$IN" "$TMP/input.nii.gz"
bex_prov deepmri cpu repo=Deep_MRI_brain_extraction@714dac1 model=OASIS_ISBR_LPBA40__trained_CNN.save theano=1.0.4
# implicit relative imports (utils/, NNet_Core/) resolve from the repo cwd; it only writes to -output
( cd "$REPO" && "$PY" deep3Dpredict.py -data "$TMP/input.nii.gz" -name "$MODEL" -output "$TMP/pred/" -format nifti ) >&2
RAW="$(ls "$TMP"/pred/*_mask.nii.gz 2>/dev/null | head -1 || true)"
[ -n "$RAW" ] || { ls -la "$TMP/pred" >&2 || true; echo "deep3Dpredict produced no *_mask.nii.gz" >&2; exit 1; }
"$CONDA_ROOT/envs/bex-harness/bin/python" - "$RAW" "$IN" "$TMP/mask_hdr.nii.gz" <<'PY'
import sys, numpy as np, nibabel as nib
m, ref = nib.load(sys.argv[1]), nib.load(sys.argv[2])
d = np.asanyarray(m.dataobj)
assert d.shape[:3] == ref.shape[:3], f"deepmri output {d.shape} vs input {ref.shape}"
nib.Nifti1Image(d.astype(np.float32), ref.affine).to_filename(sys.argv[3])
PY
bex_finalize "$TMP/mask_hdr.nii.gz" "$IN" "$OUT" --thr 0.5
