"""RS2-Net (RSS-Net) rodent skull-stripping inference helper.

Runs the RS2 nnU-Net-style predictor on a single NIfTI volume and writes a
binary (0/1) brain mask in the same grid and orientation as the input.

This script is invoked by run_rs2net.sh. It lives in its own module (rather
than a python -c string) so that the predictor's multiprocessing "spawn"
export pool can safely re-import it under the __main__ guard.
"""

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="RS2-Net single-volume inference")
    parser.add_argument("--in_file", required=True)
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    # Make the RS2 package importable.
    if args.repo not in sys.path:
        sys.path.insert(0, args.repo)

    import torch

    # The pretrained checkpoint was saved from a torch.compile'd model, so its
    # state_dict keys carry the "_orig_mod." prefix and the predictor wraps the
    # network with torch.compile before load_state_dict. Force the "eager"
    # backend so we keep the key-prefix compatibility without invoking the
    # inductor C++/triton compilation path (unnecessary and fragile on CPU).
    _orig_compile = torch.compile

    def _eager_compile(model, *rest, **kwargs):
        kwargs["backend"] = "eager"
        return _orig_compile(model, **kwargs)

    torch.compile = _eager_compile

    # PyTorch >= 2.6 defaults torch.load(weights_only=True), which rejects the
    # numpy scalars pickled in this trusted checkpoint. Restore the legacy
    # behaviour for the predictor's internal torch.load call.
    _orig_load = torch.load

    def _load_full(*rest, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*rest, **kwargs)

    torch.load = _load_full

    import nibabel as nib
    from RS2.inference.predict import predict_from_raw_data

    device = torch.device(args.device)
    perform_everything_on_gpu = args.device == "cuda"

    work_dir = tempfile.mkdtemp(prefix="rs2net_")
    in_dir = os.path.join(work_dir, "in")
    out_dir = os.path.join(work_dir, "out")
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # RS2 requires inputs named <case>_0000.nii.gz.
    case = "case"
    staged_input = os.path.join(in_dir, f"{case}_0000.nii.gz")
    shutil.copyfile(args.in_file, staged_input)

    try:
        predict_from_raw_data(
            in_dir,
            out_dir,
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_gpu=perform_everything_on_gpu,
            verbose=False,
            save_probabilities=False,
            overwrite=True,
            checkpoint_name=args.model,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
            device=device,
        )

        # Output filename mirrors the input basename: <case>_0000.nii.gz.
        pred_path = os.path.join(out_dir, f"{case}_0000.nii.gz")
        if not os.path.isfile(pred_path):
            candidates = [f for f in os.listdir(out_dir) if f.endswith(".nii.gz")]
            if not candidates:
                print(f"ERROR: no prediction produced in {out_dir}", file=sys.stderr)
                return 2
            pred_path = os.path.join(out_dir, candidates[0])

        # Reference geometry from the original input.
        ref = nib.load(args.in_file)
        pred_img = nib.load(pred_path)
        pred_data = np.asanyarray(pred_img.dataobj)

        if pred_data.shape != ref.shape[: pred_data.ndim]:
            # nnU-Net reverts to original shape; a mismatch means we must
            # resample onto the input grid with nearest-neighbour.
            from nibabel.processing import resample_from_to

            pred_img = resample_from_to(pred_img, (ref.shape, ref.affine), order=0)
            pred_data = np.asanyarray(pred_img.dataobj)

        mask = (pred_data > 0.5).astype(np.uint8)

        out_img = nib.Nifti1Image(mask, ref.affine, ref.header)
        out_img.set_data_dtype(np.uint8)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
        nib.save(out_img, args.out_file)

        n_pos = int(mask.sum())
        print(f"RS2NET_OK voxels_positive={n_pos} shape={mask.shape}")
        if n_pos == 0:
            print("ERROR: predicted mask is empty", file=sys.stderr)
            return 3
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
