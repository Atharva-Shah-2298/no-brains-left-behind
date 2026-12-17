"""EVAC+ brain extraction inference (dipy.nn.evac.EVACPlus).

Reads a T1 NIfTI, runs the EVAC+ deep-learning brain extractor, and writes a
binary (0/1) brain mask in the same grid and orientation as the input.

The model is human-trained (Park et al. 2022); cross-species inputs will
execute but Dice may be poor.
"""

import argparse
import sys

import nibabel as nib
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="EVAC+ brain extraction")
    parser.add_argument("in_path", help="input T1 NIfTI")
    parser.add_argument("out_path", help="output binary mask NIfTI")
    parser.add_argument("--gpu", action="store_true", help="use CUDA if available")
    args = parser.parse_args()

    from dipy.nn.evac import EVACPlus

    img = nib.load(args.in_path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine

    model = EVACPlus(verbose=True, use_cuda=args.gpu)
    mask = model.predict(data, affine)

    mask_bin = (np.asarray(mask) > 0.5).astype(np.uint8)
    if mask_bin.shape != data.shape:
        print(
            f"ERROR: mask shape {mask_bin.shape} != input shape {data.shape}",
            file=sys.stderr,
        )
        return 1
    if mask_bin.sum() == 0:
        print("ERROR: predicted mask is empty", file=sys.stderr)
        return 1

    out = nib.Nifti1Image(mask_bin, img.affine, img.header)
    out.header.set_data_dtype(np.uint8)
    nib.save(out, args.out_path)
    print(f"OK wrote {args.out_path} voxels={int(mask_bin.sum())} shape={mask_bin.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
