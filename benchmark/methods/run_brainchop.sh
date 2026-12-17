#!/usr/bin/env bash
# Brain extraction wrapper: brainchop / MindGrab (omnimodal MeshNet skull strip)
# Usage: run_brainchop.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as the input.
#
# MindGrab ships only as a TF.js (browser) model in the brainchop repo. There is
# no python/CLI inference path upstream. This wrapper reconstructs the exact
# MeshNet architecture in PyTorch from the tfjs manifest (model.json topology)
# and loads the raw float32 weights from model.bin, then runs a single forward
# pass on the CPU/GPU. This reproduces the browser inference pipeline
# (conform to 256^3, min-max normalize, 25-layer dilated Conv3D + GELU MeshNet,
# 2-class argmax at threshold 0.5) without a browser.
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
PY="$M/envs/conda/bex-dl/bin/python"
MODEL_DIR="$M/envs/repos/brainchop/public/models/mindgrab"

if [ "$USE_GPU" -eq 0 ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

DEVICE="cpu"
if [ "$USE_GPU" -eq 1 ]; then
    DEVICE="cuda"
fi

"$PY" - "$IN" "$OUT" "$MODEL_DIR" "$DEVICE" <<'PYEOF'
import json
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nibabel.processing import conform, resample_from_to
from scipy.ndimage import label as cc_label

in_path, out_path, model_dir, device_str = sys.argv[1:5]
device = torch.device(device_str if (torch.cuda.is_available() or device_str == "cpu") else "cpu")

GRID = 256
PAD = 20  # cropPadding from brainchop-parameters.js (mindgrab)

# ---- Load tfjs manifest (topology + weight specs) --------------------------
with open(f"{model_dir}/model.json") as fh:
    spec = json.load(fh)

layers = spec["modelTopology"]["model_config"]["config"]["layers"]
weights_meta = spec["weightsManifest"][0]["weights"]
raw = np.fromfile(f"{model_dir}/model.bin", dtype="<f4")

weights = {}
offset = 0
for w in weights_meta:
    n = int(np.prod(w["shape"]))
    weights[w["name"]] = raw[offset:offset + n].reshape(w["shape"])
    offset += n
assert offset == raw.size, f"weight buffer mismatch {offset} != {raw.size}"


# ---- Reconstruct MeshNet in PyTorch ----------------------------------------
class MeshNet(nn.Module):
    def __init__(self, layer_cfgs):
        super().__init__()
        self.blocks = nn.ModuleList()
        for cfg in layer_cfgs:
            c = cfg["config"]
            k = c["kernel_size"]
            dil = c["dilation_rate"]
            # 'same' padding for odd kernels: pad = dilation * (k-1) / 2
            pad = [d * (kk - 1) // 2 for kk, d in zip(k, dil)]
            conv = nn.Conv3d(
                in_channels=weights[c["name"] + "/kernel"].shape[3],
                out_channels=c["filters"],
                kernel_size=tuple(k),
                dilation=tuple(dil),
                padding=tuple(pad),
                bias=c.get("use_bias", True),
            )
            # Keras kernel [kd,kh,kw,in,out] -> torch [out,in,kd,kh,kw]
            kern = weights[c["name"] + "/kernel"]
            conv.weight.data = torch.from_numpy(
                np.ascontiguousarray(kern.transpose(4, 3, 0, 1, 2))
            )
            if c.get("use_bias", True):
                conv.bias.data = torch.from_numpy(
                    np.ascontiguousarray(weights[c["name"] + "/bias"])
                )
            self.blocks.append(conv)

    def forward(self, x):
        # brainchop applies, per Conv3D block: conv -> instance-norm (per channel,
        # over D,H,W, eps 1e-5, no affine) -> GELU. The final 'output' 2-class
        # conv has no norm and no activation. Skipping the instance-norm makes the
        # 25-layer stack diverge to +/-1e17, so it is essential.
        n = len(self.blocks)
        eps = 1e-5
        for i, conv in enumerate(self.blocks):
            x = conv(x)
            if i < n - 1:
                mean = x.mean(dim=(2, 3, 4), keepdim=True)
                var = x.var(dim=(2, 3, 4), keepdim=True, unbiased=False)
                x = (x - mean) * torch.rsqrt(var + eps)
                x = F.gelu(x, approximate="tanh")  # tf.js gelu uses tanh approx
        return x


conv_cfgs = [ly for ly in layers if ly["class_name"] == "Conv3D"]
model = MeshNet(conv_cfgs).to(device).eval()

# ---- Conform input to 256^3 @ 1mm RAS (NiiVue conform upstream of the model)
img = nib.load(in_path)

# HUMAN-SCALE FOV RESCALE (same fix as run_synthstrip.sh; see AUDIT_ROUND2_FINDINGS.md).
# brainchop/MindGrab hard-conforms every input to a 256^3 @ 1mm cube -- a 256 mm human head
# box. A rat (FOV ~25.6 mm) or rabbit (~30.0 mm) brain then spans ~25 voxels of that cube,
# far below the ~150-voxel apparent scale the net was trained on, so it under-segments.
# Harness inconsistency, NOT a brainchop limitation: ROBEX and SynthStrip already get this
# rescale. Header-only change (voxel array untouched), so the predicted mask returns on an
# identical voxel grid and we re-stamp the ORIGINAL affine at the end.
# Large-FOV inputs (pig 173 mm, human) pass through unchanged.
_zooms = np.array(img.header.get_zooms()[:3], float)
_shape = np.array(img.shape[:3], float)
_maxfov = float((_shape * _zooms).max())
if _maxfov < 150.0:
    _scale = 180.0 / _maxfov
    _newz = _zooms * _scale
    _R = img.affine[:3, :3].copy()
    _dc = _R / np.linalg.norm(_R, axis=0, keepdims=True)
    _newR = _dc * _newz
    _aff = np.eye(4)
    _aff[:3, :3] = _newR
    _aff[:3, 3] = -_newR.dot((_shape - 1) / 2.0)
    conf_src = nib.Nifti1Image(np.asanyarray(img.dataobj), _aff)
    conf_src.header.set_zooms(tuple(_newz))
    print(f"brainchop: human-scale FOV rescale maxfov={_maxfov:.1f}mm scale={_scale:.3f}",
          file=sys.stderr)
else:
    conf_src = img
conf_img = conform(conf_src, (GRID, GRID, GRID), (1.0, 1.0, 1.0), order=1)
conf = np.asanyarray(conf_img.dataobj).astype(np.float32)

# Min-max normalize (brainchop default; quantile norm disabled for mindgrab).
mn, mx = float(conf.min()), float(conf.max())
conf_norm = (conf - mn) / (mx - mn) if mx > mn else conf * 0.0

# ---- Head threshold + crop bbox + padding (brainchop inference-logic.js) ----
thr = 0.5 * float(conf_norm.max())  # applyMriThreshold(slices_3d, 0.5)
head = conf_norm > thr
if head.any():
    idx = np.where(head)
    r0, r1 = int(idx[0].min()), int(idx[0].max())
    c0, c1 = int(idx[1].min()), int(idx[1].max())
    d0, d1 = int(idx[2].min()), int(idx[2].max())
else:
    r0, r1, c0, c1, d0, d1 = 0, GRID - 1, 0, GRID - 1, 0, GRID - 1

r0 = max(0, r0 - PAD); r1 = min(GRID - 1, r1 + PAD)
c0 = max(0, c0 - PAD); c1 = min(GRID - 1, c1 + PAD)
d0 = max(0, d0 - PAD); d1 = min(GRID - 1, d1 + PAD)

crop = conf_norm[r0:r1 + 1, c0:c1 + 1, d0:d1 + 1]

# enableTranspose: tf.js tensor3d.transpose() reverses all axes (perm [2,1,0]).
crop_t = np.transpose(crop, (2, 1, 0))

# ---- Inference on the cropped, transposed region ---------------------------
with torch.no_grad():
    x = torch.from_numpy(np.ascontiguousarray(crop_t)[None, None]).to(device)
    logits = model(x)  # [1,2,dz,dy,dx]
    pred_t = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

# Transpose the label volume back, then restore into the full 256^3 cube.
pred_crop = np.transpose(pred_t, (2, 1, 0))
conf_mask = np.zeros((GRID, GRID, GRID), dtype=np.uint8)
conf_mask[r0:r1 + 1, c0:c1 + 1, d0:d1 + 1] = pred_crop

# ---- Resample the conformed mask back to the native input grid -------------
mask_img = nib.Nifti1Image(conf_mask.astype(np.float32), conf_img.affine, conf_img.header)
native_mask_img = resample_from_to(mask_img, (conf_src.shape, conf_src.affine), order=0)
# conf_src shares img's voxel grid 1:1 (rescale was header-only), so this array is
# already aligned with the native input; the original affine is re-stamped on write.
mask_native = (np.asanyarray(native_mask_img.dataobj) > 0.5).astype(np.uint8)

# Keep the largest connected component (brainchop applies bwlabels cleanup).
if mask_native.any():
    lab, num = cc_label(mask_native)
    if num > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        mask_native = (lab == int(sizes.argmax())).astype(np.uint8)

mask_native = (mask_native > 0).astype(np.uint8)
out = nib.Nifti1Image(mask_native, img.affine, img.header)
out.set_data_dtype(np.uint8)
nib.save(out, out_path)
print(f"brainchop/mindgrab mask voxels: {int(mask_native.sum())}", file=sys.stderr)
PYEOF

echo "Wrote mask: $OUT"
