#!/bin/bash
# ANTsPyNet human brain extraction: antspynet.brain_extraction(img, modality=M) -> probability -> mask >0.5.
# Human-trained 3D U-Net (ANTs-trained). M follows the contrast options in the brain_extraction docstring
# ("t1": T1-weighted MRI, "t2": T2 MRI) matched to the benchmark contrast of each species:
#   T2w data (marmoset NA216, rat/mouse CAMRI RARE) -> "t2"; T1w data (human, macaque, pig, rabbit, dog) -> "t1".
# Usage: run_antspynet_human.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# CPU only: the env carries CPU TensorFlow (CUDA wheels removed to fit the grg1 disk cap); --gpu is ignored.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
ENV="$BEXM/envs/bex-antspynet"; W="$BEXM/weights/antspynet"
case "$BEX_SPECIES" in marmoset|rat|mouse) MOD=t2 ;; *) MOD=t1 ;; esac
bex_need "$ENV/bin/python" "$W/brainExtractionRobustT1.h5" "$W/brainExtractionRobustT2.h5" "$W/S_template3.nii.gz"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=3 KERAS_HOME="$W" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bex_prov antspynet_human cpu "antspynet=$("$ENV/bin/python" -c 'import importlib.metadata as m;print(m.version("antspynet"))')" "modality=$MOD"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
"$ENV/bin/python" - "$IN" "$TMP/prob.nii.gz" "$W" "$MOD" <<'PY'
import sys, ants, antspynet
from antspynet.utilities import set_antsxnet_cache_directory
inp, out, cache, mod = sys.argv[1:5]
set_antsxnet_cache_directory(cache)
img = ants.image_read(inp)
prob = antspynet.brain_extraction(img, modality=mod, verbose=False)
ants.image_write(prob, out)
PY
bex_finalize "$TMP/prob.nii.gz" "$IN" "$OUT" --thr 0.5
