#!/bin/bash
# "bidirectional" = Pontes-Filho et al. 2021 mouse fMRI skull stripper (github.com/sidneyp/skull-stripper
# @35e6bb5, checkpoint paper_weights/skull-stripper-paper.pth; U-Net definition from
# mateuszbuda/brain-segmentation-pytorch @d45f890 loaded via torch.hub source="local").
# Per-slice preprocessing exactly as upstream run.py (--normalize): min-max to 0-255, uint8, 1->3 ch,
# Resize(225,225), CenterCrop(256), ToTensor, threshold 0.5; the crop/resize are inverted to put each
# slice mask back on the native slice grid.
# Preset: one model, no species switch. Slices are taken on the 3rd axis after a header-only
# reorientation to RSP, the axis convention of the training data (masks/*.nii: coronal slices on axis 3);
# bex_finalize maps the mask back to the input axes.
# Usage: run_bidirectional.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
PY="$BEXM/envs/bex-rodent-torch/bin/python"
W="$BEXM/repos/skull-stripper/paper_weights/skull-stripper-paper.pth"
HUB="$BEXM/repos/brain-segmentation-pytorch"
bex_need "$PY" "$W" "$HUB/hubconf.py"
export PYTHONNOUSERSITE=1
TMP="$(mktemp -d /tmp/bex_bidir.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
bex_prov bidirectional "$DEV" weights=skull-stripper-paper.pth orient=RSP slice_axis=2
"$PY" - "$IN" "$TMP/pred.nii.gz" "$W" "$HUB" "$DEV" <<'PY' >&2
import sys
import numpy as np, nibabel as nib, torch
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform, apply_orientation, inv_ornt_aff
from PIL import Image
from torchvision import transforms
from skimage.transform import resize
src, dst, wpath, hub, dev = sys.argv[1:6]
img = nib.load(src)
d = np.asanyarray(img.dataobj).astype(np.float64)
if d.ndim > 3:
    d = d.reshape(d.shape[:3] + (-1,))[..., 0]
t = ornt_transform(io_orientation(img.affine), axcodes2ornt(("R", "S", "P")))
vol = apply_orientation(d, t)
aff = img.affine @ inv_ornt_aff(t, d.shape)
model = torch.hub.load(hub, "unet", source="local", in_channels=3, out_channels=1, init_features=32, pretrained=False)
model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
model.eval().to(dev)
trans = transforms.Compose([transforms.Resize((225, 225)), transforms.CenterCrop(256), transforms.ToTensor()])
off = (256 - 225) // 2
mask = np.zeros(vol.shape, np.uint8)
for k in range(vol.shape[2]):
    s = vol[:, :, k]
    rng = s.max() - s.min()
    if rng == 0:
        continue
    u8 = np.uint8(255 * (s - s.min()) / rng)
    x = trans(Image.fromarray(np.stack((u8,) * 3, -1))).unsqueeze(0).to(dev)
    with torch.no_grad():
        p = model(x).cpu().numpy()[0, 0]
    m225 = (p > 0.5).astype(np.uint8)[off:off + 225, off:off + 225]
    mask[:, :, k] = resize(m225, s.shape, order=0, preserve_range=True, anti_aliasing=False) > 0.5
nib.save(nib.Nifti1Image(mask, aff), dst)
print("bidirectional: mask vox", int(mask.sum()), "device", dev)
PY
bex_finalize "$TMP/pred.nii.gz" "$IN" "$OUT"
