#!/bin/bash
# PREEMACS brain mask module (BM, "PREEMASK"; Garcia-Saldivar et al. 2021 Front. Neurosci.;
# github.com/pGarciaS/PREEMACS @c57835c, monkey_deepbrain/). deepbrain-architecture 3D U-Net retrained
# on macaques (TF frozen graph models/graph.pb). Runs the repo's Extractor.run unchanged (resize to
# 128^3, divide by max, prob resized back to input shape) with the 0.5 threshold of its
# Mdeepbrain-extractor CLI. Upstream feeds M1's T1_conform (manual/interactive reorient + crop + N4 +
# conform); that module is interactive, so the CNN is applied to the benchmark input as given.
# Single macaque model, no species option. Upstream code uses the TF2 tf.compat.v1 API (its container
# pip-installs current tensorflow): env bex-tf2 = tensorflow-cpu 2.15.1, so --gpu still runs on CPU.
# Usage: run_preemacs.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
PY="$BEXM/envs/bex-tf2/bin/python"; REPO="$BEXM/repos/PREEMACS/monkey_deepbrain"
bex_need "$PY" "$REPO/deepbrain/models/graph.pb" "$IN"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONPATH="$REPO" PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=2
TMP="$(mktemp -d /tmp/preemacs_XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
bex_prov preemacs cpu repo=PREEMACS@c57835c model=monkey_deepbrain/graph.pb tf=2.15.1
"$PY" - "$IN" "$TMP/prob_mask.nii.gz" <<'PY' >&2
import sys
import numpy as np, nibabel as nib
from deepbrain import Extractor
img = nib.load(sys.argv[1])
prob = Extractor().run(img.get_fdata())
mask = (prob > 0.5).astype(np.uint8)
nib.Nifti1Image(mask, img.affine).to_filename(sys.argv[2])
print("preemacs prob max %.3f, mask vox %d" % (float(prob.max()), int(mask.sum())))
PY
bex_finalize "$TMP/prob_mask.nii.gz" "$IN" "$OUT" --thr 0.5
