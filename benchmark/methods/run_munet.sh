#!/usr/bin/env bash
# Trimmed OOD (fast-skip): not run on pig|rabbit|dog to save compute; excluded from the table, not scored as 0.
case "${BEX_SPECIES:-}" in pig|rabbit|dog) echo "not applicable: mouse-only method on non-rodent (trimmed)" >&2; exit 3;; esac
# Brain extraction wrapper: MU-Net (DL, mouse T2w brain MRI)
# Multi-task U-Net for simultaneous segmentation and skull-stripping of mouse brain MRI.
# Repo: envs/repos/MU-Net (Hierakonpolis/MU-Net), pretrained weights bundled in repo.
# Usage: run_munet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Writes a binary (0/1) brain mask in the same grid/orientation as the input.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
USE_GPU="False"
if [ "${3:-}" = "--gpu" ]; then
    USE_GPU="True"
fi

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"
REPO="$M/envs/repos/MU-Net"

if [ "$USE_GPU" = "False" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

IN_ABS="$(cd "$(dirname "$IN")" && pwd)/$(basename "$IN")"
OUT_ABS="$OUT"

"$PY" - "$IN_ABS" "$OUT_ABS" "$REPO" "$USE_GPU" <<'PYEOF'
import sys, os, glob, shutil, tempfile
import numpy as np

# MU-Net's SaveVolume passes pad as a flat sequence, e.g. (0,0,0,0,0,0) in
# torch F.pad ordering (last-axis-first, [before, after] per axis). Modern
# numpy (>=1.20) rejects a flat even-length pad_width and requires shape
# (ndim, 2). Patch np.pad to reshape a flat pad into per-axis pairs, reversing
# the axis order so the torch-style ordering maps correctly onto numpy axes.
_orig_pad = np.pad
def _compat_pad(array, pad_width, *a, **k):
    pw = pad_width
    try:
        flat = np.asarray(pw).reshape(-1)
    except Exception:
        flat = None
    if flat is not None and flat.ndim == 1 and flat.size == 2 * getattr(array, "ndim", 0) and flat.size not in (0, 2):
        pairs = flat.reshape(-1, 2)[::-1]  # torch last-axis-first -> numpy first-axis-first
        pw = [(int(b), int(af)) for b, af in pairs]
    return _orig_pad(array, pw, *a, **k)
np.pad = _compat_pad

in_path, out_path, repo_dir, use_gpu_str = sys.argv[1:5]
use_gpu = use_gpu_str == "True"

# torch 2.6+ defaults weights_only=True which cannot unpickle the bundled
# .tar checkpoints (they contain numpy scalars). Force weights_only=False.
import torch
_orig_load = torch.load
def _patched_load(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)
torch.load = _patched_load

# The repo uses relative paths for its weight folders, so run from the repo dir.
os.chdir(repo_dir)
sys.path.insert(0, repo_dir)
import funcs
import nibabel as nib

work = tempfile.mkdtemp(prefix="munet_")
local_in = os.path.join(work, "vol.nii.gz")
shutil.copy(in_path, local_in)


def run_once(use_bbox):
    # Clear any prior mask outputs in the work dir.
    for f in glob.glob(os.path.join(work, "*_Mask.nii.gz")):
        os.remove(f)
    args = [
        "--overwrite", "True",
        "--useGPU", "True" if use_gpu else "False",
        "--multinet", "True",
        "--boundingbox", "True" if use_bbox else "False",
        local_in,
    ]
    volume_list, opt = funcs.GetFilesOptions(args)
    funcs.Segment(volume_list, opt)
    hits = glob.glob(os.path.join(work, "*_Mask.nii.gz"))
    return hits[0] if hits else None


# Try with the auxiliary bounding-box network first (recommended default);
# fall back to no bounding box if the aux net fails to localize the brain.
mask_path = run_once(use_bbox=True)
if mask_path is None:
    print("Bounding-box network produced no mask; retrying with --boundingbox False", file=sys.stderr)
    mask_path = run_once(use_bbox=False)

if mask_path is None:
    print("ERROR: MU-Net produced no mask output", file=sys.stderr)
    sys.exit(1)

# Binarize and write onto the input grid/orientation.
ref = nib.load(in_path)
mask_img = nib.load(mask_path)
mask = np.asarray(mask_img.dataobj)
if mask.shape != ref.shape:
    print("ERROR: mask shape %s != input shape %s" % (mask.shape, ref.shape), file=sys.stderr)
    sys.exit(1)
binary = (mask > 0.5).astype(np.uint8)
out = nib.Nifti1Image(binary, ref.affine, ref.header)
out.header.set_data_dtype(np.uint8)
nib.save(out, out_path)

shutil.rmtree(work, ignore_errors=True)
print("MU-Net mask voxels:", int(binary.sum()))
PYEOF

echo "MU-Net mask written to $OUT"
