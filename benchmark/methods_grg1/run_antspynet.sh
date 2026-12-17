#!/bin/bash
# ANTsPyNet mouse brain extraction: antspynet.mouse_brain_extraction(img, modality="t2") -> binary mask.
# 3D U-Net (mouseT2wBrainExtraction3D) applied after a centre-of-mass translation into the ANTsXNet
# B-spline T2w mouse template domain (176^3); probability mapped back to the input grid, thresholded at 0.5.
# The only MRI modality the function offers is "t2" (the "ex5*" options are embryonic histology), so every
# species runs the same call (mouse-trained model; other species = out-of-domain evidence).
# Usage: run_antspynet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# CPU only: the env carries CPU TensorFlow (CUDA wheels removed to fit the grg1 disk cap); --gpu is ignored.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
ENV="$BEXM/envs/bex-antspynet"; W="$BEXM/weights/antspynet"
bex_need "$ENV/bin/python" "$W/mouseT2wBrainExtraction3D.h5" "$W/bsplineT2MouseTemplate.nii.gz" "$W/bsplineT2MouseTemplateBrainMask.nii.gz"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=3 KERAS_HOME="$W" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bex_prov antspynet cpu "antspynet=$("$ENV/bin/python" -c 'import importlib.metadata as m;print(m.version("antspynet"))')" modality=t2
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
"$ENV/bin/python" - "$IN" "$TMP/prob.nii.gz" "$W" <<'PY'
import sys, ants, antspynet
from antspynet.utilities import set_antsxnet_cache_directory
inp, out, cache = sys.argv[1:4]
set_antsxnet_cache_directory(cache)
img = ants.image_read(inp)
prob = antspynet.mouse_brain_extraction(img, modality="t2", return_isotropic_output=False, verbose=False)
ants.image_write(prob, out)
PY
bex_finalize "$TMP/prob.nii.gz" "$IN" "$OUT" --thr 0.5
