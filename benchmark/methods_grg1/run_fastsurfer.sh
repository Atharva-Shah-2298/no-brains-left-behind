#!/bin/bash
# FastSurferCNN (VINN, Henschel et al. 2020/2022; FastSurfer v2.6.1) seg-only -> brain mask.
# Usage: run_fastsurfer.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# run_prediction.py conforms the input (FastSurfer defaults: --vox_size min, --image_size auto,
# LIA), predicts aparc.DKTatlas+aseg and derives mri/mask.mgz (dilate 5, erode 4, largest
# component; reduce_to_aseg.create_mask). That mask is mapped back onto the input voxel grid
# (nearest neighbour through world coordinates). No species option exists (human-trained);
# every species runs with the same documented defaults.
# Empty-prediction handling (not tuning): upstream asserts when the network labels no voxel
# (create_mask) or a hemisphere has no WM (flip_wm_islands, a seg-only cosmetic step that does
# not touch the mask). We run run_prediction unchanged via runpy with those two asserts turned
# into an empty mask / skipped WM-island flip, so an empty prediction is written as a result.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$(readlink -f "$1")"; OUT="$2"
ENV="$CONDA_ROOT/envs/bex-fastsurfer"; PY="$ENV/bin/python"
FS="$BEXM/repos/FastSurfer"; CK="$BEXM/weights/fastsurfer"
bex_need "$PY" "$FS/FastSurferCNN/run_prediction.py" \
  "$CK/aparc_vinn_axial_v2.0.0.pkl" "$CK/aparc_vinn_coronal_v2.0.0.pkl" "$CK/aparc_vinn_sagittal_v2.0.0.pkl"
if [ "${3:-}" = "--gpu" ]; then DEV=cuda; VAGG=auto; else DEV=cpu; VAGG=cpu; export CUDA_VISIBLE_DEVICES=""; fi
export PYTHONNOUSERSITE=1 PYTHONPATH="$FS" FASTSURFER_HOME="$FS"
TMP="$(mktemp -d /tmp/bex_fastsurfer.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
bex_prov fastsurfer "$DEV" version=v2.6.1 ckpt=aparc_vinn_v2.0.0
set +e
"$PY" - "$FS/FastSurferCNN/run_prediction.py" --t1 "$IN" --sid subj --sd "$TMP" \
  --ckpt_ax "$CK/aparc_vinn_axial_v2.0.0.pkl" --ckpt_cor "$CK/aparc_vinn_coronal_v2.0.0.pkl" \
  --ckpt_sag "$CK/aparc_vinn_sagittal_v2.0.0.pkl" \
  --device "$DEV" --viewagg_device "$VAGG" --threads "${BEX_THREADS:-8}" >"$TMP/fs.log" 2>&1 <<'PY'
import runpy, sys
import numpy as np
import FastSurferCNN.reduce_to_aseg as rta
_create_mask = rta.create_mask
def create_mask(aseg_data, dnum, enum):
    if not np.any(aseg_data):
        print("BEX: all-background segmentation -> empty brainmask", file=sys.stderr)
        return np.zeros(aseg_data.shape, np.uint8)
    return _create_mask(aseg_data, dnum, enum)
def clean_segmentation(seg, vox_vol):
    mask = create_mask(seg, 5, 4)
    seg = rta.mask_segmentation(seg, mask, vox_vol)
    try:
        seg = rta.flip_wm_islands(seg)
    except AssertionError:
        print("BEX: no WM component in a hemisphere -> WM-island flip skipped (mask unaffected)", file=sys.stderr)
    return seg, mask
rta.create_mask, rta.clean_segmentation = create_mask, clean_segmentation
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
PY
RC=$?
set -e
grep '^BEX:' "$TMP/fs.log" >&2 || true
M="$TMP/subj/mri/mask.mgz"
if [ "$RC" -ne 0 ] || [ ! -f "$M" ]; then
  tail -25 "$TMP/fs.log" >&2; echo "fastsurfer: run_prediction failed rc=$RC" >&2; exit 1
fi
bex_finalize "$M" "$IN" "$OUT" --thr 0 --resample
