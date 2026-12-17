#!/bin/bash
# PigBET (Li, Sutkus et al. 2025; 2.5D sag/cor/ax U-Net, EfficientNet-B3 encoder, majority vote)
# -> binary brain mask (input grid). Usage: run_pigbet.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Upstream pipeline (github.com/Nutrition-Health-Neuroscience-DilgerLab/PigBET @4a188e6):
#   1) inference/preskullstripe.sh: mcflirt (no-op for one 3D volume, skipped) + FSL `fast -B`;
#      the model reads the bias-restored *_restore image.
#   2) README "Orientation Helper": reorient the scan to the PigBET training pose before inference.
#      PigBET slices fixed array axes (ax=0, cor=1, sag=2) in an IAL pose; we reorient by the header
#      to the closest IAL frame (exact axis permutation/flip, no resampling) and map the mask back.
#   3) inference/inference.py with the published *_state.pth checkpoints, mask_threshold 0.5,
#      Python majority vote (>=2 of 3 views). Intensity normalisation is PigBET's own min-max.
# No species option (pig-trained); every species runs through the same pipeline.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$(readlink -f "$1")"; OUT="$2"
PY="$BEXM/envs/pigbet/bin/python"; REPO="$BEXM/repos/PigBET"; W="$BEXM/weights/pigbet"
FSLENV="$BEXM/envs/fsl-fast"
bex_need "$PY" "$REPO/inference/inference.py" "$FSLENV/bin/fast" \
  "$W/Unet_efficientnet-b3_sag_state.pth" "$W/Unet_efficientnet-b3_cor_state.pth" "$W/Unet_efficientnet-b3_ax_state.pth"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg NO_ALBUMENTATIONS_UPDATE=1
TMP="$(mktemp -d /tmp/bex_pigbet.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/images"
bex_prov pigbet "$DEV" repo=4a188e6 encoder=efficientnet-b3 preproc=fast-B+IAL
# 1) FSL FAST bias-field restoration (PigBET preskullstripe.sh: `fast -B`)
( export FSLDIR="$FSLENV" FSLOUTPUTTYPE=NIFTI_GZ; "$FSLENV/bin/fast" -B -o "$TMP/fast" "$IN" >"$TMP/fast.log" 2>&1 ) \
  || { tail -5 "$TMP/fast.log" >&2; echo "pigbet: fast -B failed" >&2; exit 1; }
[ -s "$TMP/fast_restore.nii.gz" ] || { echo "pigbet: no fast_restore output" >&2; exit 1; }
# 2) reorient restored image to the IAL training pose (header-exact permutation/flip)
"$PY" - "$TMP/fast_restore.nii.gz" "$TMP/images/pigbetcase.nii.gz" <<'PY' >&2
import sys, numpy as np, nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation, inv_ornt_aff
src, dst = sys.argv[1:3]
img = nib.load(src); data = np.asarray(img.get_fdata(), dtype=np.float32)
t = ornt_transform(io_orientation(img.affine), axcodes2ornt(("I", "A", "L")))
out = nib.Nifti1Image(apply_orientation(data, t), img.affine @ inv_ornt_aff(t, data.shape))
out.header.set_data_dtype(np.float32); nib.save(out, dst)
print(f"pigbet: reorient {''.join(nib.aff2axcodes(img.affine))}->{''.join(nib.aff2axcodes(out.affine))} shape {data.shape}->{out.shape}")
PY
# 3) PigBET inference (writes only under $TMP)
( cd "$REPO/inference" && "$PY" inference.py --images_dir "$TMP/images" --study_name "$TMP/study" \
    --model_sag_path "$W/Unet_efficientnet-b3_sag_state.pth" --model_cor_path "$W/Unet_efficientnet-b3_cor_state.pth" \
    --model_ax_path "$W/Unet_efficientnet-b3_ax_state.pth" --encoder_type efficientnet-b3 \
    --device "$DEV" --image_suffix "" >"$TMP/pigbet.log" 2>&1 ) \
  || { tail -20 "$TMP/pigbet.log" >&2; echo "pigbet: inference failed" >&2; exit 1; }
M="$TMP/study/final_out/pigbetcase_mask.nii.gz"
[ -f "$M" ] || { tail -20 "$TMP/pigbet.log" >&2; echo "pigbet: no final mask" >&2; exit 1; }
# mask is in the IAL frame with the staged affine; finalize maps the axis order back exactly
bex_finalize "$M" "$IN" "$OUT"
