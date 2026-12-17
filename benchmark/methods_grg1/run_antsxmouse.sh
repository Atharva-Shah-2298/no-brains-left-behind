#!/bin/bash
# ANTsXMouse brain extraction = the published ANTsX mouse pipeline (Tustison et al. 2025 Nat Commun,
# doi:10.1038/s41467-025-66741-5; github.com/ntustison/ANTsXMouseBrainMapping README "Mouse brain extraction"):
#   ants.n4_bias_field_correction(img, rescale_intensities=True, shrink_factor=2,
#       convergence={'iters':[50,50,50,50],'tol':0.0}, spline_param=20)
#   -> antspynet.mouse_brain_extraction(n4, modality='t2') -> probability >0.5.
# Differs from run_antspynet.sh (raw mouse_brain_extraction call, no N4) only by that documented N4 step.
# Same mouse-trained model for every species (other species = out-of-domain evidence).
# Usage: run_antsxmouse.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# CPU only: the env carries CPU TensorFlow (CUDA wheels removed to fit the grg1 disk cap); --gpu is ignored.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
ENV="$BEXM/envs/bex-antspynet"; W="$BEXM/weights/antspynet"
bex_need "$ENV/bin/python" "$W/mouseT2wBrainExtraction3D.h5" "$W/bsplineT2MouseTemplate.nii.gz" "$W/bsplineT2MouseTemplateBrainMask.nii.gz"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=3 KERAS_HOME="$W" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bex_prov antsxmouse cpu "antspynet=$("$ENV/bin/python" -c 'import importlib.metadata as m;print(m.version("antspynet"))')" modality=t2 n4=1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
"$ENV/bin/python" - "$IN" "$TMP/prob.nii.gz" "$W" <<'PY'
import sys, ants, antspynet
from antspynet.utilities import set_antsxnet_cache_directory
inp, out, cache = sys.argv[1:4]
set_antsxnet_cache_directory(cache)
img = ants.image_read(inp)
n4 = ants.n4_bias_field_correction(img, rescale_intensities=True, shrink_factor=2,
                                   convergence={"iters": [50, 50, 50, 50], "tol": 0.0},
                                   spline_param=20, verbose=False)
prob = antspynet.mouse_brain_extraction(n4, modality="t2", verbose=False)
ants.image_write(prob, out)
PY
bex_finalize "$TMP/prob.nii.gz" "$IN" "$OUT" --thr 0.5
