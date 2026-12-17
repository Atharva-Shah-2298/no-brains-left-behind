"""Inference driver for CAMRI RodentMRISkullStripping 2D U-Net (rat).

Loads the pretrained rat 2D U-Net (Keras 2 / TF1-era .hdf5) with the tf_keras
legacy API, runs the repo sliding-window inference, and writes a binary
brain mask on the input grid.
"""
import argparse
import os
import sys

import numpy as np
import SimpleITK as sitk

REPO = "/N/scratch/atsubhas/brain-extraction-methods/envs/repos/RodentMRISkullStripping"
WEIGHTS = os.path.join(REPO, "rbm", "scripts", "rat_brain-2d_unet.hdf5")
sys.path.insert(0, REPO)

import tf_keras as keras
from tf_keras import backend as K

from rbm.core.paras import PreParas, KerasParas
from rbm.core.eval import out_LabelHot_map_2D
from rbm.core.utils import min_max_normalization, resample_img


def dice_coef(y_true, y_pred):
    a = K.flatten(y_true)
    b = K.flatten(y_pred)
    intersection = K.sum(a * b)
    return (2.0 * intersection + K.epsilon()) / (K.sum(a) + K.sum(b) + K.epsilon())


def dice_coef_loss(y_true, y_pred):
    return -dice_coef(y_true, y_pred)


class FastNet:
    """Thin wrapper so repo code can call .predict cheaply (eager call)."""

    def __init__(self, model):
        self.model = model

    def predict(self, x, batch_size=1, verbose=0):
        return self.model(x, training=False).numpy()


def main():
    parser = argparse.ArgumentParser(prog="camri_infer")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("-s", "--voxsize", type=float, default=0.1)
    args = parser.parse_args()

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    model = keras.models.load_model(
        WEIGHTS,
        custom_objects={"dice_coef_loss": dice_coef_loss, "dice_coef": dice_coef},
    )
    seg_net = FastNet(model)

    pre_paras = PreParas()
    pre_paras.patch_dims = [1, 128, 128]
    pre_paras.patch_label_dims = [1, 128, 128]
    pre_paras.patch_strides = [1, 32, 32]
    pre_paras.n_class = 2

    keras_paras = KerasParas()
    keras_paras.outID = 0
    keras_paras.thd = 0.5
    keras_paras.loss = "dice_coef_loss"
    keras_paras.img_format = "channels_last"

    imgobj = sitk.ReadImage(args.input)
    resampled = resample_img(
        imgobj,
        new_spacing=[args.voxsize, args.voxsize, args.voxsize],
        interpolator=sitk.sitkLinear,
    )
    img_array = sitk.GetArrayFromImage(resampled)
    normed = min_max_normalization(img_array)
    label_map, _ = out_LabelHot_map_2D(normed, seg_net, pre_paras, keras_paras)

    out_label_img = sitk.GetImageFromArray(label_map.astype(np.uint8))
    out_label_img.CopyInformation(resampled)
    back = resample_img(
        out_label_img,
        new_spacing=imgobj.GetSpacing(),
        new_size=imgobj.GetSize(),
        interpolator=sitk.sitkNearestNeighbor,
    )
    # ensure strictly binary 0/1
    back = sitk.Cast(sitk.BinaryThreshold(back, 1, 65535, 1, 0), sitk.sitkUInt8)
    sitk.WriteImage(back, args.output)
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
