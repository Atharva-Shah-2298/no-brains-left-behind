"""Inference wrapper for sidneyp/skull-stripper (Pontes-Filho 2021 mouse fMRI 2D U-Net).

Reproduces the preprocessing in the upstream run.py exactly (per-slice: normalize to
0-255, 1->3 channel, Resize(225,225) then CenterCrop(256), U-Net, threshold 0.5),
then inverts the geometric transform to place each predicted slice mask back on the
native input grid and writes a binary NIfTI mask on the same grid as the input.
"""

import argparse
import sys

import numpy as np
import nibabel as nib
import torch
from PIL import Image
from torchvision import transforms
from skimage.transform import resize as sk_resize


def normalize_image(image: np.ndarray) -> np.ndarray:
    rng = np.max(image) - np.min(image)
    if rng == 0:
        return np.zeros_like(image, dtype=np.float64)
    return 255.0 * ((image - np.min(image)) / rng)


def cvt1to3channels(one_channel: np.ndarray) -> np.ndarray:
    return np.stack((one_channel,) * 3, axis=-1)


def load_model(weights_path: str, hub_dir: str, use_gpu: bool):
    torch.hub.set_dir(hub_dir)
    # load model definition from the locally-cloned hub repo (offline)
    model = torch.hub.load(
        "mateuszbuda/brain-segmentation-pytorch",
        "unet",
        in_channels=3,
        out_channels=1,
        init_features=32,
        pretrained=False,
        source="github",
    )
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    if use_gpu and torch.cuda.is_available():
        model = model.cuda()
        return model, True
    return model, False


def predict_slice(model, slice2d: np.ndarray, on_gpu: bool) -> np.ndarray:
    """Return a native-resolution binary mask for one 2D slice.

    Mirrors run.py: normalize->uint8->3ch->Resize(225,225)->CenterCrop(256)->ToTensor.
    Then inverts CenterCrop (crop central 225x225) and Resize (back to native H,W).
    """
    native_h, native_w = slice2d.shape
    img = normalize_image(slice2d.astype(np.float64))
    img = np.uint8(img)
    img3 = cvt1to3channels(img)
    pil = Image.fromarray(np.uint8(img3))
    trans = transforms.Compose(
        [
            transforms.Resize((225, 225)),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
        ]
    )
    tensor = trans(pil).unsqueeze(0)
    if on_gpu:
        tensor = tensor.cuda()
    with torch.no_grad():
        pred = model(tensor)
    pred_np = pred.cpu().numpy()[0, 0, :, :]  # 256x256
    mask256 = (pred_np > 0.5).astype(np.uint8)

    # invert CenterCrop(256) applied to a 225x225 image: the 225x225 content is
    # centered inside the 256 canvas. offset = (256-225)//2 = 15 (torchvision pads
    # symmetrically with floor on the top/left).
    off = (256 - 225) // 2  # 15
    mask225 = mask256[off:off + 225, off:off + 225]

    # invert Resize((225,225)) back to native slice shape (nearest for labels)
    mask_native = sk_resize(
        mask225,
        output_shape=(native_h, native_w),
        order=0,
        mode="constant",
        cval=0,
        anti_aliasing=False,
        preserve_range=True,
    )
    return (mask_native > 0.5).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out_mask")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--hub-dir", required=True)
    ap.add_argument("--slice-axis", type=int, default=2)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    nii = nib.load(args.image)
    vol = nii.get_fdata()
    if vol.ndim == 4:
        vol = vol[..., 0]
    if vol.ndim != 3:
        print(f"ERROR: expected 3D volume, got shape {vol.shape}", file=sys.stderr)
        return 2

    model, on_gpu = load_model(args.weights, args.hub_dir, args.gpu)
    print(f"model loaded, on_gpu={on_gpu}, vol shape={vol.shape}, "
          f"slice_axis={args.slice_axis}")

    mask = np.zeros(vol.shape, dtype=np.uint8)
    axis = args.slice_axis
    n_slices = vol.shape[axis]
    for idx in range(n_slices):
        sl = np.take(vol, idx, axis=axis)  # 2D slice
        if np.max(sl) - np.min(sl) == 0:
            continue
        m = predict_slice(model, sl, on_gpu)
        # write back along the slice axis
        slicer = [slice(None)] * 3
        slicer[axis] = idx
        mask[tuple(slicer)] = m

    out = nib.Nifti1Image(mask.astype(np.uint8), nii.affine, nii.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, args.out_mask)
    print(f"saved mask: nonzero voxels = {int(mask.sum())} / {mask.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
