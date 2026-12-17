#!/usr/bin/env bash
# Brain extraction wrapper: deepbrain (DL, TensorFlow 1.x frozen graph)
# Usage: run_deepbrain.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as the input.
#
# The upstream pip package hardcodes a wrong model path
# (models/extractor/graph_v2.pb) that does not match the shipped layout
# (models/graph_v2.pb). We therefore load the frozen graph directly with an
# explicit path instead of importing deepbrain.Extractor, and we run under a
# dedicated py37 + tensorflow<2 venv created by the sbatch SETUP.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
USE_GPU=0
if [ "${3:-}" = "--gpu" ]; then
    USE_GPU=1
fi

M=/N/scratch/atsubhas/brain-extraction-methods
VENV="$M/envs/venvs/deepbrain"
PY="$VENV/bin/python"
PB_FILE="$M/envs/repos/deepbrain/deepbrain/models/graph_v2.pb"

if [ ! -x "$PY" ]; then
    echo "deepbrain venv python not found at $PY (sbatch SETUP must create it)" >&2
    exit 3
fi
if [ ! -f "$PB_FILE" ]; then
    echo "deepbrain frozen graph not found at $PB_FILE" >&2
    exit 4
fi

if [ "$USE_GPU" -eq 0 ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

TMP_MASK="$(mktemp --suffix=.nii.gz)"
trap 'rm -f "$TMP_MASK"' EXIT

PB_FILE="$PB_FILE" "$PY" - "$IN" "$TMP_MASK" <<'PYEOF'
import os
import sys

import numpy as np
import nibabel as nib
from skimage.transform import resize

# TF 1.x style API. Works under tensorflow<2 directly, and under tf.compat.v1
# if a v2 install is ever used.
import tensorflow as tf
if not hasattr(tf, "Session"):
    tf = tf.compat.v1  # type: ignore

pb_file = os.environ["PB_FILE"]
in_path, mask_path = sys.argv[1], sys.argv[2]

SIZE = 128

img_nii = nib.load(in_path)
image = np.asarray(img_nii.get_fdata(), dtype=np.float32)
shape = image.shape

# Load frozen graph directly (bypass the mispackaged Extractor path).
graph = tf.Graph()
sess = tf.Session(graph=graph)
gfile = getattr(tf, "gfile", None)
open_fn = gfile.FastGFile if gfile is not None else open
with open_fn(pb_file, "rb") as f:
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(f.read())
with graph.as_default():
    tf.import_graph_def(graph_def)

t_img = graph.get_tensor_by_name("import/img:0")
t_training = graph.get_tensor_by_name("import/training:0")
t_prob = graph.get_tensor_by_name("import/prob:0")

# Preprocess exactly like deepbrain.Extractor.run
resized = resize(image, (SIZE, SIZE, SIZE), mode="constant", anti_aliasing=True)
maxval = np.max(resized)
if maxval > 0:
    resized = resized / maxval
net_in = np.reshape(resized, [1, SIZE, SIZE, SIZE, 1])

prob = sess.run(t_prob, feed_dict={t_training: False, t_img: net_in}).squeeze()
prob = resize(prob, shape, mode="constant", anti_aliasing=True)

mask = (prob > 0.5).astype(np.uint8)
out = nib.Nifti1Image(mask, img_nii.affine, img_nii.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, mask_path)
print("deepbrain prob range", float(prob.min()), float(prob.max()),
      "mask voxels", int(mask.sum()))
PYEOF

# Final binarize/copy into the requested output path, preserving input grid.
"$PY" - "$TMP_MASK" "$OUT" <<'PYEOF'
import sys

import numpy as np
import nibabel as nib

src, dst = sys.argv[1], sys.argv[2]
img = nib.load(src)
data = (np.asarray(img.dataobj) > 0.5).astype(np.uint8)
out = nib.Nifti1Image(data, img.affine, img.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, dst)
PYEOF

echo "deepbrain mask written to $OUT"
