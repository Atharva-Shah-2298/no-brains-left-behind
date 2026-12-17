"""Standalone full-auto SAMson brain extraction inference.

Reproduces the fully automated pipeline from the CanalsLab/SAMson notebook
(box generator from an anatomical template + median_otsu central-slice box +
per-slice SAM ViT-H mask prediction + morphological cleanup) without the
notebook's interactive plotting or per-dataset manual tuning.

The only non-trivial per-dataset knobs in the notebook are initial_slice and
final_slice, which map the subject anteroposterior extent onto the template.
Here they default to the template's brain-containing slice range, detected
automatically from the template foreground, and can be overridden with the
SAMSON_INIT_SLICE / SAMSON_FINAL_SLICE environment variables.
"""

import argparse
import os

import cv2
import nibabel as nib
import numpy as np
import torch
from dipy.segment.mask import median_otsu
from scipy import ndimage
from segment_anything import SamPredictor, sam_model_registry
from skimage.morphology import binary_closing, binary_dilation, binary_erosion


def remove_separate_pixels(mask):
    """Keep only the largest connected component of a binary mask."""
    labeled_array, _ = ndimage.label(mask)
    region_sizes = np.bincount(labeled_array.ravel())
    largest_label = np.argmax(region_sizes[1:]) + 1
    largest_component_mask = labeled_array == largest_label
    return np.where(largest_component_mask, 1, 0)


def remove_lobes_and_separate_pixels(mask, otsu=False):
    """Remove lobes and isolated pixel groups from a binary mask."""
    if np.any(mask):
        footprint_size_range = [2, 5, 20] if otsu else [1, 2, 3]
        for i in footprint_size_range:
            mask_erd = binary_erosion(mask, footprint=np.ones((i, i)))
            if np.any(mask_erd):
                labeled_array, _ = ndimage.label(mask_erd)
                region_sizes = np.bincount(labeled_array.ravel())
                largest_label = np.argmax(region_sizes[1:]) + 1
                largest_component_mask = labeled_array == largest_label
                result_array = mask_erd.copy()
                result_array[largest_component_mask] = 0
                result_array_dil = binary_dilation(result_array, footprint=np.ones((i, i)))
                mask = np.where(mask, 1, 0)
                result_array_dil = np.where(result_array_dil, 1, 0)
                mask_final = mask - result_array_dil
            else:
                mask_final = mask
            mask = remove_separate_pixels(mask_final)
    return mask


def generate_boxes_from_template(template_path):
    """Compute per-slice bounding boxes and relative coordinates from a template."""
    template_nifti = nib.load(template_path)
    template_data = template_nifti.get_fdata()
    num_slices = template_nifti.header.get_data_shape()[2]

    template_boxes_edges = []
    for i in range(num_slices):
        slice_data = np.rot90(template_data[:, :, i])
        output_array = np.zeros_like(slice_data)
        non_zero_indices = np.argwhere(slice_data > 0.5)
        if len(non_zero_indices):
            min_row, min_col = np.min(non_zero_indices, axis=0)
            max_row, max_col = np.max(non_zero_indices, axis=0)
            output_array[min_row:max_row + 1, min_col:max_col + 1] = 1
            output_array = output_array.astype(int)
        bbox_indices = np.argwhere(output_array != 0)
        if np.any(bbox_indices):
            yu, xl = np.min(bbox_indices, axis=0)
            yd, xr = np.max(bbox_indices, axis=0)
            template_boxes_edges.append([xl, yu, xr, yd])
        else:
            template_boxes_edges.append([0, 0, 0, 0])

    central_slice_index = round(num_slices / 2)
    central_box = template_boxes_edges[central_slice_index]
    width_x = central_box[2] - central_box[0]
    width_y = central_box[3] - central_box[1]
    central_x = central_box[0] + width_x / 2
    central_y = central_box[1] + width_y / 2

    relative_coordinates = []
    for bbox in template_boxes_edges:
        p_x_left = (central_x - bbox[0]) / width_x
        p_x_right = (bbox[2] - central_x) / width_x
        p_y_up = (central_y - bbox[1]) / width_y
        p_y_down = (bbox[3] - central_y) / width_y
        relative_coordinates.append([p_x_left, p_y_up, p_x_right, p_y_down])

    return template_boxes_edges, relative_coordinates


def auto_slice_range(template_path, threshold=0.05):
    """Detect first/last template slices whose foreground fraction exceeds a threshold."""
    template_data = nib.load(template_path).get_fdata()
    fractions = [(np.rot90(template_data[:, :, i]) > 0.5).mean()
                 for i in range(template_data.shape[2])]
    valid = [i for i, f in enumerate(fractions) if f >= threshold]
    if not valid:
        return 0, template_data.shape[2] - 1
    return valid[0], valid[-1]


def generate_boxes(subject, template_path, relative_coordinates, initial_slice,
                   final_slice, median_radius, numpass):
    """Generate per-slice bounding boxes for a (possibly reoriented) subject volume."""
    boxes_edges = []
    subject_number_of_slices = subject.shape[2]
    template_number_of_slices = nib.load(template_path).header.get_data_shape()[2]

    z_template = np.linspace(0, 1, template_number_of_slices)
    z_subject = np.linspace(z_template[initial_slice], z_template[final_slice],
                            subject_number_of_slices)
    central_slice_index_subject = np.abs(z_subject - 0.5).argmin()

    interpolated_coordinates = []
    for z in z_subject:
        previous_index = np.searchsorted(z_template, z, side="right") - 1
        next_index = np.searchsorted(z_template, z, side="left")
        if previous_index == next_index:
            interpolated_coordinates.append(
                relative_coordinates[np.abs(z_template - z).argmin()])
        else:
            prev_weights = np.array(relative_coordinates[previous_index])
            next_weights = np.array(relative_coordinates[next_index])
            interpolated_coordinates.append(list(
                prev_weights + (z - z_template[previous_index]) * (
                    (next_weights - prev_weights)
                    / (z_template[next_index] - z_template[previous_index]))))

    _, mask = median_otsu(subject, median_radius=median_radius, numpass=numpass)

    central_slice_mask = np.rot90(mask[:, :, central_slice_index_subject])
    central_slice_mask = remove_lobes_and_separate_pixels(central_slice_mask, otsu=True)
    indices = np.argwhere(central_slice_mask != 0)
    if np.any(indices):
        yu, xl = np.min(indices, axis=0)
        yd, xr = np.max(indices, axis=0)
        central_slice_box_edges = [xl, yu, xr, yd]
    else:
        central_slice_box_edges = [0, 0, 0, 0]

    width_x = central_slice_box_edges[2] - central_slice_box_edges[0]
    width_y = central_slice_box_edges[3] - central_slice_box_edges[1]
    central_x = central_slice_box_edges[0] + width_x / 2
    central_y = central_slice_box_edges[1] + width_y / 2

    for i in range(subject_number_of_slices):
        xl = central_x - width_x * interpolated_coordinates[i][0]
        xr = central_x + width_x * interpolated_coordinates[i][2]
        yu = central_y - width_y * interpolated_coordinates[i][1]
        yd = central_y + width_y * interpolated_coordinates[i][3]
        boxes_edges.append([xl, yu, xr, yd])

    return boxes_edges, mask


def main():
    parser = argparse.ArgumentParser(description="Full-auto SAMson brain extraction")
    parser.add_argument("in_path")
    parser.add_argument("out_path")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reorient", action="store_true")
    args = parser.parse_args()

    subject_nifti = nib.load(args.in_path)
    subject = subject_nifti.get_fdata()
    if subject.ndim > 3:
        subject = np.squeeze(subject)
        while subject.ndim > 3:
            subject = subject[..., 0]
    if args.reorient:
        subject = np.flip(subject, axis=2)

    init_slice = int(os.environ.get("SAMSON_INIT_SLICE", -1))
    final_slice = int(os.environ.get("SAMSON_FINAL_SLICE", -1))
    if init_slice < 0 or final_slice < 0:
        init_slice, final_slice = auto_slice_range(args.template)
    print(f"Using template slice range: {init_slice}..{final_slice}", flush=True)

    _, relative_coordinates = generate_boxes_from_template(args.template)

    median_radius, numpass = (2, 5) if subject.shape[1] < 140 else (1, 3)
    boxes, _ = generate_boxes(subject, args.template, relative_coordinates,
                              init_slice, final_slice, median_radius, numpass)

    sam = sam_model_registry["vit_h"](checkpoint=args.checkpoint)
    sam.to(device=args.device)
    predictor = SamPredictor(sam)

    sam_mask_list = []
    for slice_index in range(subject.shape[2]):
        box = np.array(boxes[slice_index])
        image = np.rot90(subject[:, :, slice_index]).astype(np.float32)
        max_val = np.max(image)
        if max_val <= 0:
            sam_mask_list.append(np.zeros(image.shape, dtype=int))
            continue
        image_norm = (image / max_val) * 255
        image_rgb = cv2.cvtColor(image_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        predictor.set_image(image_rgb)
        masks, _, _ = predictor.predict(
            point_coords=None, point_labels=None, box=box[None, :], multimask_output=False)
        mask = masks[0]
        mask = remove_lobes_and_separate_pixels(mask)
        mask = binary_closing(mask, footprint=np.ones((2, 2)))
        sam_mask_list.append(mask)

    array = np.array(sam_mask_list)
    array = np.transpose(array, (2, 1, 0))
    array = np.rot90(array, k=2)
    array = np.flip(array, axis=0)
    if args.reorient:
        array = np.flip(array, axis=2)
    array = (np.asarray(array) > 0.5).astype(np.uint8)

    out = nib.Nifti1Image(array, affine=subject_nifti.affine, header=subject_nifti.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, args.out_path)
    print(f"Saved mask: shape={array.shape} voxels={int(array.sum())}", flush=True)


if __name__ == "__main__":
    main()
