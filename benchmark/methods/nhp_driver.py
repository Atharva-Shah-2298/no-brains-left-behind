#!/usr/bin/env python
"""Driver for NHP-BrainExtraction (DeepBet U-Net) inference.

Loads the PRIME-DE macaque U-Net checkpoint with weights_only=False (the
checkpoint stores numpy objects that the torch>=2.6 safe loader rejects),
runs muSkullStrip's predict_volumes, and writes a binary 0/1 brain mask in
the input grid and orientation.
"""
import argparse
import glob
import os
import sys
import tempfile

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

REPO = os.environ["NHP_REPO"]
sys.path.insert(0, os.path.join(REPO, "UNet_Model"))

# The repo (2021) calls nibabel's get_data(), which is expired and raises in
# nibabel >= 5. Restore a working shim so dataset.py / function.py load volumes.
from nibabel.dataobj_images import DataobjImage  # noqa: E402


def _get_data(self, caching="fill"):  # noqa: ARG001
    return np.asanyarray(self.dataobj)


DataobjImage.get_data = _get_data

from function import predict_volumes  # noqa: E402
from model import UNet2d  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="NHP-BrainExtraction driver")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    train_model = UNet2d(dim_in=3, num_conv_block=5, kernel_root=16)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    train_model.load_state_dict(checkpoint["state_dict"])
    model = nn.Sequential(train_model, nn.Softmax2d())

    tmp_dir = tempfile.mkdtemp(prefix="nhp_")
    predict_volumes(
        model,
        cimg_in=args.inp,
        bmsk_in=None,
        rescale_dim=256,
        save_dice=False,
        save_nii=True,
        nii_outdir=tmp_dir,
        suffix="pre_mask",
        ed_iter=0,
    )

    produced = glob.glob(os.path.join(tmp_dir, "*_pre_mask.nii.gz"))
    if not produced:
        raise RuntimeError("predict_volumes did not produce a mask")

    mask_img = nib.load(produced[0])
    data = (np.asarray(mask_img.dataobj) > 0.5).astype(np.uint8)
    out_img = nib.Nifti1Image(data, mask_img.affine)
    out_img.set_data_dtype(np.uint8)
    nib.save(out_img, args.out)
    print("wrote", args.out, "nonzero_voxels", int(data.sum()), "shape", data.shape)


if __name__ == "__main__":
    main()
