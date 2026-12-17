#!/bin/bash
# CAMRI RodentMRISkullStripping ("rbm"; github.com/CAMRIatUNC/RodentMRISkullStripping @dfa1a12):
# rat 2D U-Net (rbm/scripts/rat_brain-2d_unet.hdf5, shipped in the repo), 128x128 patches, stride 32,
# run exactly like rbm.scripts.rbm.brain_seg_prediction (resample to -s voxsize, min-max normalise,
# out_LabelHot_map_2D, nearest-neighbour back to the input grid).
# Presets:
#  - orientation: input reoriented (header only, no interpolation) to RIA = the CAMRI rat training
#    convention (coronal slices on the 3rd axis, which is what the 2D U-Net slides over); the mask is
#    mapped back to the input axes by bex_finalize.
#  - voxsize (-s): rat 0.1 mm (rbm default, "default = 0.1 for rats"). The tool has no setting for other
#    species and is resolution-in-voxels, so other species are resampled to the rat-equivalent grid
#    0.1 * (V_species / V_rat)^(1/3) using fixed literature-typical brain volumes (no test-data tuning);
#    capped so the short in-plane side keeps >=160 voxels (128-voxel patch must fit).
# Usage: run_camri.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; source "$HERE/_grg1_env.sh"
IN="$1"; OUT="$2"
DEV=cpu; if [ "${3:-}" = "--gpu" ]; then DEV=cuda; export TF_FORCE_GPU_ALLOW_GROWTH=true; else export CUDA_VISIBLE_DEVICES=""; fi
PY="$BEXM/envs/bex-rodent-tf/bin/python"
REPO="$BEXM/repos/RodentMRISkullStripping"
W="$REPO/rbm/scripts/rat_brain-2d_unet.hdf5"
bex_need "$PY" "$W"
# typical adult brain volume (mL) -> rat-equivalent grid scale
case "$BEX_SPECIES" in
  rat) VBR=2.3;; mouse) VBR=0.45;; marmoset) VBR=8;; rabbit) VBR=10;; macaque) VBR=90;;
  dog) VBR=80;; pig) VBR=120;; human) VBR=1300;; *) bex_infra "unknown species $BEX_SPECIES";;
esac
export PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONPATH="$REPO"
TMP="$(mktemp -d /tmp/bex_camri.XXXXXX)"; trap 'rm -rf "$TMP"' EXIT
"$PY" - "$IN" "$TMP/pred.nii.gz" "$W" "$VBR" "$DEV" "$BEX_SPECIES" <<'PY' >&2
import sys
import numpy as np
np.int = int  # rbm.core.utils uses the removed np.int alias
import nibabel as nib
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform, apply_orientation, inv_ornt_aff
import SimpleITK as sitk
src, dst, wpath, vbr, dev, species = sys.argv[1:7]
img = nib.load(src)
d = np.asanyarray(img.dataobj).astype(np.float32)
if d.ndim > 3:
    d = d.reshape(d.shape[:3] + (-1,))[..., 0]
t = ornt_transform(io_orientation(img.affine), axcodes2ornt(("R", "I", "A")))
ria = nib.Nifti1Image(apply_orientation(d, t), img.affine @ inv_ornt_aff(t, d.shape))
nib.save(ria, dst + ".ria.nii.gz")
imgobj = sitk.ReadImage(dst + ".ria.nii.gz")
sp, sz = np.array(imgobj.GetSpacing()), np.array(imgobj.GetSize())
v = 0.1 if species == "rat" else 0.1 * (float(vbr) / 2.3) ** (1 / 3)
v = max(0.02, min(v, float(min(sz[0] * sp[0], sz[1] * sp[1])) / 160.0))
print(f"camri: voxsize={v:.4f} mm (species={species})", flush=True)
import tensorflow as tf
from tensorflow import keras
from rbm.core.paras import PreParas, KerasParas
from rbm.core.dice import dice_coef, dice_coef_loss
from rbm.core.eval import out_LabelHot_map_2D
from rbm.core.utils import min_max_normalization, resample_img
print("tf", tf.__version__, "gpus", tf.config.list_physical_devices("GPU"), flush=True)
model = keras.models.load_model(wpath, custom_objects={"dice_coef_loss": dice_coef_loss, "dice_coef": dice_coef})
class Net:  # rbm calls seg_net.predict per patch; a direct call is the same forward pass without overhead
    def predict(self, x, batch_size=1, verbose=0):
        return model(x, training=False).numpy()
pre = PreParas(); pre.patch_dims = [1, 128, 128]; pre.patch_label_dims = [1, 128, 128]
pre.patch_strides = [1, 32, 32]; pre.n_class = 2
kp = KerasParas(); kp.outID = 0; kp.thd = 0.5; kp.loss = "dice_coef_loss"; kp.img_format = "channels_last"
res = resample_img(imgobj, new_spacing=[v, v, v], interpolator=sitk.sitkLinear)
arr = min_max_normalization(sitk.GetArrayFromImage(res))
print("camri: resampled grid", arr.shape, flush=True)
lab, _ = out_LabelHot_map_2D(arr, Net(), pre, kp)
o = sitk.GetImageFromArray(lab.astype(np.uint8)); o.CopyInformation(res)
back = resample_img(o, new_spacing=imgobj.GetSpacing(), new_size=imgobj.GetSize(), interpolator=sitk.sitkNearestNeighbor)
m = sitk.GetArrayFromImage(back).transpose(2, 1, 0) > 0  # sitk (z,y,x) -> nibabel (x,y,z)
nib.save(nib.Nifti1Image(m.astype(np.uint8), ria.affine), dst)
print("camri: mask vox", int(m.sum()), flush=True)
PY
bex_prov camri "$DEV" weights=rat_brain-2d_unet.hdf5 repo=dfa1a12 orient=RIA vbrain_ml="$VBR"
bex_finalize "$TMP/pred.nii.gz" "$IN" "$OUT"
