#!/bin/bash
# NHP-BrainExtraction "DeepBet" 2D U-Net (Wang et al. 2021 NeuroImage 235:118001;
# github.com/HumanBrainED/NHP-BrainExtraction @975baef). Runs the repo's predict_volumes exactly as
# its muSkullStrip.py CLI does (3-slice input, 5 conv blocks, kernel root 16, rescale 256, ed_iter 0;
# the tool itself keeps the largest component and fills holes).
# Checkpoint per species from the repo's model zoo (README "The trained models"):
#   pig   -> Site-All-T-epoch_36_update_with_Site_Pigs_09.model ("The pig model")
#   human -> Site-Human-epoch_08.model (the human-trained initial model; trained on NFBS -> circular on NFBS)
#   other -> Site-All-T-epoch_36_update_with_Site_6_plus_7-epoch_09.model (12+7 macaque release model);
#            no marmoset/rodent/rabbit/dog checkpoint exists in the zoo.
# Usage: run_nhp.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
REPO="$BEXM/repos/NHP-BrainExtraction"; MODELS="$REPO/UNet_Model/models"
PY="$(bex_pyenv bex-hdbet)"
case "$BEX_SPECIES" in
  pig)   MODEL="$MODELS/Site-All-T-epoch_36_update_with_Site_Pigs_09.model" ;;
  human) MODEL="$MODELS/Site-Human-epoch_08.model" ;;
  *)     MODEL="$MODELS/Site-All-T-epoch_36_update_with_Site_6_plus_7-epoch_09.model" ;;
esac
bex_need "$PY" "$MODEL" "$REPO/UNet_Model/function.py" "$IN"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; else export CUDA_VISIBLE_DEVICES=""; fi
export PYTHONNOUSERSITE=1 NHP_REPO="$REPO"
TMP="$(mktemp -d /tmp/nhp_XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
cp "$IN" "$TMP/in.nii.gz"
bex_prov nhp "$DEV" repo=NHP-BrainExtraction@975baef model="$(basename "$MODEL")"
"$PY" - "$TMP/in.nii.gz" "$MODEL" "$TMP/out" <<'PY' >&2
import os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.environ["NHP_REPO"], "UNet_Model"))
# 2021 code calls nibabel get_data(), removed in nibabel>=5: restore it as a plain dataobj read.
from nibabel.dataobj_images import DataobjImage
DataobjImage.get_data = lambda self, caching="fill": np.asanyarray(self.dataobj)
from function import predict_volumes
from model import UNet2d
inp, model_path, outdir = sys.argv[1:4]
net = UNet2d(dim_in=3, num_conv_block=5, kernel_root=16)
# checkpoint pickles numpy objects -> torch>=2.6 safe loader rejects it; trusted upstream file
ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
net.load_state_dict(ckpt["state_dict"])
model = nn.Sequential(net, nn.Softmax2d())
print("nhp device:", "cuda" if torch.cuda.is_available() else "cpu")
with torch.no_grad():
    predict_volumes(model, cimg_in=inp, bmsk_in=None, rescale_dim=256, save_dice=False,
                    save_nii=True, nii_outdir=outdir, suffix="pre_mask", ed_iter=0)
PY
RAW="$TMP/out/in_pre_mask.nii.gz"
[ -f "$RAW" ] || { ls -la "$TMP/out" >&2 || true; echo "predict_volumes produced no mask" >&2; exit 1; }
bex_finalize "$RAW" "$IN" "$OUT" --thr 0.5
