#!/bin/bash
# BrainMaGe (Thakur et al. 2020, NeuroImage; CBICA/BrainMaGe @2c8395b) modality-agnostic 3D
# Res-U-Net (resunet_ma.pt) -> binary brain mask (input grid). Usage: run_brainmage.sh <in> <out> [--gpu]
# Uses the repo's single-subject path (brain_mage_single_run -> tester.test_single_run.infer_single_ma):
# percentile normalisation, array resize to 128^3, threshold 0.9, slice-wise hole fill, largest CC,
# resize back to the input array. README step 1 puts inputs in SRI-24 "LPS/RAI space" (training
# space); atlas registration is not part of the single-run tool and is not done here, but the array
# is reoriented by the header (exact permutation/flip, no resampling) to SRI-24's LPS voxel order and
# the mask mapped back. Empty prediction: upstream postprocess_prediction crashes (argmax of an empty
# list); we patch only that case to return the empty mask (a result, exit 0). No species option.
# Env: reuses bex-fastsurfer (torch 2.5.1+cu121, scikit-image, scipy, nibabel); `bids` (pybids) is
# imported by BrainMaGe.utils.csv_creator_adv but unused on this path -> import stub under $TMP.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$(readlink -f "$1")"; OUT="$2"
PY="$CONDA_ROOT/envs/bex-fastsurfer/bin/python"; REPO="$BEXM/repos/BrainMaGe"
WT="$BEXM/weights/brainmage/resunet_ma.pt"
bex_need "$PY" "$REPO/BrainMaGe/tester/test_single_run.py" "$WT"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=0; else export CUDA_VISIBLE_DEVICES=""; fi
TMP="$(mktemp -d /tmp/bex_brainmage.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/shim/bids"; echo "BIDSLayout = None  # unused stub" > "$TMP/shim/bids/__init__.py"
export PYTHONNOUSERSITE=1 PYTHONPATH="$REPO:$TMP/shim"
bex_prov brainmage "$([ "$DEV" = cpu ] && echo cpu || echo cuda)" weights=resunet_ma.pt repo=2c8395b orient=LPS
"$PY" - "$IN" "$TMP" "$WT" "$DEV" <<'PY' >&2
import sys, numpy as np, nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation, inv_ornt_aff
import BrainMaGe.tester.test_single_run as tsr
inp, tmp, wt, dev = sys.argv[1:5]
_post = tsr.postprocess_prediction
def postprocess_prediction(seg):
    if not np.any(seg):
        print("BEX: empty prediction -> empty mask")
        return seg
    return _post(seg)
tsr.postprocess_prediction = postprocess_prediction
img = nib.load(inp); data = np.asanyarray(img.dataobj).astype(np.float32)
t = ornt_transform(io_orientation(img.affine), axcodes2ornt(("L", "P", "S")))
lps = nib.Nifti1Image(apply_orientation(data, t), img.affine @ inv_ornt_aff(t, data.shape))
nib.save(lps, f"{tmp}/in_lps.nii.gz")
print(f"brainmage: reorient {''.join(nib.aff2axcodes(img.affine))}->LPS shape {data.shape}->{lps.shape}")
tsr.infer_single_ma(f"{tmp}/in_lps.nii.gz", f"{tmp}/mask_lps.nii.gz", wt, mask_path=None, device=dev)
PY
# mask is in LPS voxel order with the reoriented affine; finalize maps the axis order back exactly
bex_finalize "$TMP/mask_lps.nii.gz" "$IN" "$OUT"
