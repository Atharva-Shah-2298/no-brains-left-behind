#!/bin/bash
# BEN (Yu et al. 2022 eLife; github.com/yu02019/BEN @e2fe902, legacy Keras release), pretrained
# weights from dataset_release (Google Drive 1aBrvDWtXRcLbwj3lKCln9SIcF-WWOt1D). Inference as
# utils/inference.inference_pipeline: read_from_nii(need_resize=256, Hu_window='auto', need_rotate),
# backbone_network(256,256, BN_list=[1]*10), predict, save_pred_to_nii(need_threshold).
# Species presets (dataset_release/README.md weight list; BEN_infer.py "-check": 'RIA' for rodents,
# 'RPI' for NHPs):
#   rat      Rat-T2WI-94T-CAMRI_epoch20__06230958   RIA
#   mouse    Mouse_T2WI_7T_2022_07191047            RIA
#   marmoset Marmoset_T2WI_94T_2022_07191203        RPI
#   macaque  Macaque-T1WI-76_03222044               RPI
#   human    Human_UKB_tune_epoch20__09071548       RPI   (Human-T1WI-UKB-3T)
# No BEN weight exists for pig/rabbit/dog; the weight README says "use BEN to load the pretrained
# weights for the closest corresponding species", so declared fallbacks are used (no domain adaptation):
#   rabbit   Rat-T2WI-94T-CAMRI (Glires, lissencephalic)  RIA
#   pig, dog Macaque-T1WI (large gyrencephalic, T1w)       RPI
# Usage: run_ben.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; export TF_FORCE_GPU_ALLOW_GROWTH=true; else export CUDA_VISIBLE_DEVICES=""; fi
PY="$BEXM/envs/bex-rodent-tf/bin/python"
REPO="$BEXM/repos/BEN"
case "$BEX_SPECIES" in
  rat)      WD=Rat-T2WI-94T-CAMRI_epoch20__06230958; CHK=RIA;;
  mouse)    WD=Mouse_T2WI_7T_2022_07191047;          CHK=RIA;;
  marmoset) WD=Marmoset_T2WI_94T_2022_07191203;      CHK=RPI;;
  macaque)  WD=Macaque-T1WI-76_03222044;             CHK=RPI;;
  human)    WD=Human_UKB_tune_epoch20__09071548;     CHK=RPI;;
  rabbit)   WD=Rat-T2WI-94T-CAMRI_epoch20__06230958; CHK=RIA;;
  pig|dog)  WD=Macaque-T1WI-76_03222044;             CHK=RPI;;
  *) bex_infra "unknown species $BEX_SPECIES";;
esac
WEIGHT="$BEXM/weights/ben/$WD/.hdf5"
bex_need "$PY" "$REPO/model/models_network.py" "$REPO/utils/load_data.py" "$WEIGHT"
export PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=3 MPLBACKEND=Agg
TMP="$(mktemp -d /tmp/bex_ben.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/in" "$TMP/out"
cp "$IN" "$TMP/in/scan.nii.gz"
bex_prov ben "$DEV" weight="$WD" check="$CHK" repo=e2fe902
"$PY" - "$TMP" "$WEIGHT" "$REPO" "$CHK" <<'PY' >&2
import sys, os
import numpy as np
tmp, weight, repo, chk = sys.argv[1:5]
sys.path.insert(0, repo)
import tensorflow as tf
print("tf", tf.__version__, "gpus", tf.config.list_physical_devices("GPU"), flush=True)
from model.models_network import backbone_network
from utils.load_data import read_from_nii, save_pred_to_nii
src = read_from_nii(nii_path=os.path.join(tmp, "in", "*"), need_resize=256, Hu_window="auto",
                    need_rotate=True, modality=None, check_orientation=chk)
src = np.expand_dims(src, -1)
model = backbone_network(256, 256, pretrained_weights=weight, BN_list=[1.0] * 10, droprate=None, NL_att=None)
pred = np.squeeze(np.array(model.predict(src, batch_size=16)))
save_pred_to_nii(pred=pred, save_path=os.path.join(tmp, "out") + "/", ref_path=os.path.join(tmp, "in", "*"),
                 need_resize=True, need_rotate=True, shape_list=None, need_threshold=True,
                 check_orientation=chk)
print("ben: wrote", os.listdir(os.path.join(tmp, "out")))
PY
PRED="$(ls "$TMP"/out/*.nii* 2>/dev/null | head -1)"
[ -n "$PRED" ] || { echo "ben: no mask written" >&2; exit 1; }
bex_finalize "$PRED" "$IN" "$OUT"
