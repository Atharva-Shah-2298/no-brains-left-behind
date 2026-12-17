"""Single-volume BEN inference driver.

Builds the BEN U-Net in code, loads a pretrained Keras hdf5 weight, runs
inference on one NIfTI volume and writes a binary (0/1) brain mask in the
same grid and orientation as the input.
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--weight", required=True, type=str)
    parser.add_argument("--repo", required=True, type=str)
    parser.add_argument("--check", default=None, type=str)
    args = parser.parse_args()

    sys.path.insert(0, args.repo)
    from model.models_network import backbone_network
    from utils.load_data import read_from_nii, save_pred_to_nii

    weight = args.weight
    if not weight.endswith(".hdf5"):
        weight = weight + ".hdf5"

    work = tempfile.mkdtemp(prefix="ben_")
    in_dir = os.path.join(work, "in")
    out_dir = os.path.join(work, "out")
    os.makedirs(in_dir)
    os.makedirs(out_dir)
    base = "scan.nii.gz"
    shutil.copy(args.input, os.path.join(in_dir, base))

    check = args.check if args.check else None
    src = read_from_nii(
        nii_path=os.path.join(in_dir, "*"),
        need_resize=256,
        Hu_window="auto",
        need_rotate=True,
        modality=None,
        check_orientation=check,
    )
    src = np.expand_dims(src, -1)

    model = backbone_network(
        256, 256, pretrained_weights=weight,
        BN_list=[1.0] * 10, droprate=None, NL_att=False, need_complie=False,
    )
    pred = model.predict(src, batch_size=16)
    pred = np.squeeze(np.array(pred))

    save_pred_to_nii(
        pred=pred,
        save_path=out_dir + "/",
        ref_path=os.path.join(in_dir, "*"),
        need_resize=True,
        need_rotate=True,
        need_threshold=True,
        shape_list=None,
        check_orientation=check,
    )

    produced = os.path.join(out_dir, base)
    if not os.path.exists(produced):
        cands = [f for f in os.listdir(out_dir) if f.endswith((".nii", ".nii.gz"))]
        if not cands:
            raise RuntimeError("BEN produced no output mask")
        produced = os.path.join(out_dir, cands[0])

    import SimpleITK as itk
    mask = itk.ReadImage(produced)
    arr = itk.GetArrayFromImage(mask)
    binary = (arr > 0.5).astype(np.uint8)
    out_img = itk.GetImageFromArray(binary)
    out_img.CopyInformation(mask)
    itk.WriteImage(out_img, args.output)
    print("Wrote mask:", args.output, "voxels>0:", int(binary.sum()))
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
