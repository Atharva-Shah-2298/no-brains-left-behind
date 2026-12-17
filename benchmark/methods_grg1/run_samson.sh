#!/bin/bash
# SAMson (Panadero Soler et al. 2025; github.com/CanalsLab/SAMson @4cda677), official package
# samson-mri 1.0.0 (package/dist wheel), Full-Auto mode, SAM ViT-H (sam_vit_h_4b8939.pth), bundled
# Mouse-X template anat_template_FP.
# Presets (package docs, io_conventions.md / anteroposterior_range.md):
#  - orientation: the input's anatomical axis codes from its header (--orientation, documented
#    header-based re-orientation without interpolation; mask is saved on the input grid by SAMson).
#  - anteroposterior template range: SAMson requires one per dataset; we use the package's
#    documented whole-brain default spec template=[4,33] (README spec example = article D1 preset)
#    for every species and all slices (no per-dataset/test-data selection).
# Usage: run_samson.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
ENV="$BEXM/envs/bex-rodent-torch"; PY="$ENV/bin/python"
CKPT="$BEXM/weights/samson/sam_vit_h_4b8939.pth"
bex_need "$PY" "$ENV/bin/samson" "$CKPT"
export PYTHONNOUSERSITE=1 SAMSON_HOME="$BEXM/weights/samson" MPLBACKEND=Agg
TMP="$(mktemp -d /tmp/bex_samson.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/in" "$TMP/out"
cp "$IN" "$TMP/in/image.nii.gz"
ORI="$("$PY" -c 'import sys,nibabel as nb; print("".join(nb.aff2axcodes(nb.load(sys.argv[1]).affine)))' "$IN")"
bex_prov samson "$DEV" ckpt=sam_vit_h_4b8939 template=4-33 orientation="$ORI" pkg=samson-mri-1.0.0
"$ENV/bin/samson" segment "$TMP/in/image.nii.gz" -o "$TMP/out" --mode full-auto --no-qc \
  --template 4 33 --orientation "$ORI" --checkpoint "$CKPT" --model-type vit_h --device "$DEV" >&2
PRED="$TMP/out/image_mask.nii.gz"
[ -f "$PRED" ] || { echo "samson: no mask at $PRED; got: $(ls "$TMP/out")" >&2; exit 1; }
bex_finalize "$PRED" "$IN" "$OUT"
