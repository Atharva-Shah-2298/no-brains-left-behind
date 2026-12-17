#!/bin/bash
# deepbrain Extractor (iitzco/deepbrain @dbeff0e, MIT; human T1w 3D U-Net, TF1 frozen graph graph_v2.pb).
# Runs the package's own Extractor.run (resize to 128^3, divide by max, prob resized back to the
# input shape, threshold 0.5 as in its deepbrain-extractor CLI). The released package points
# PB_FILE at models/extractor/graph_v2.pb, which the repo/wheel does not contain (it ships
# models/graph_v2.pb), so only that module path is redirected. No species option (human tool).
# Env: tensorflow-cpu 1.15.0 (py3.7); TF1 GPU builds need CUDA 10.0/cuDNN 7, so --gpu still runs on CPU
# (a 128^3 forward pass takes seconds).
# Usage: run_deepbrain.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
PY="$BEXM/envs/bex-tf1/bin/python"; REPO="$BEXM/repos/deepbrain"; PB="$REPO/deepbrain/models/graph_v2.pb"
bex_need "$PY" "$PB" "$IN"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONPATH="$REPO" TF_CPP_MIN_LOG_LEVEL=2
TMP="$(mktemp -d /tmp/deepbrain_XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
bex_prov deepbrain cpu repo=deepbrain@dbeff0e model=graph_v2.pb tf=1.15.0
"$PY" - "$IN" "$TMP/prob_mask.nii.gz" "$PB" <<'PY' >&2
import sys
import numpy as np, nibabel as nib
import deepbrain.extractor as E
E.PB_FILE = sys.argv[3]
img = nib.load(sys.argv[1])
prob = E.Extractor().run(img.get_fdata())
mask = (prob > 0.5).astype(np.uint8)
nib.Nifti1Image(mask, img.affine).to_filename(sys.argv[2])
print("deepbrain prob max %.3f, mask vox %d" % (float(prob.max()), int(mask.sum())))
PY
bex_finalize "$TMP/prob_mask.nii.gz" "$IN" "$OUT" --thr 0.5
