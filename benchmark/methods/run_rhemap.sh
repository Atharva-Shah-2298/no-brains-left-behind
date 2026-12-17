#!/bin/bash
# RheMAP brain extraction wrapper (macaque T1).
#
# RheMAP itself is a template-to-template registration toolkit, not a pure
# brain extractor. Its notebooks/warp_individual_to_templates.ipynb ships a
# skullstrip_subject() routine that IS an extractor: register a subject head
# to a reference macaque template head with ANTs, then pull the reference
# brain mask back into subject space via the inverse transform. This wrapper
# reproduces that recipe in pure Python using antspyx (ANTs), replacing the
# FSL dilation/masking with ANTs iMath so no FSL is needed.
#
# Reference = NMT v2.0 symmetric template (head + brainmask), which is the
# exact reference the RheMAP notebook uses (NMT).
#
# Usage: run_rhemap.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]
# Output: binary (0/1) brain mask in the SAME grid/orientation as input.

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: run_rhemap.sh <in.nii.gz> <out_mask.nii.gz> [--gpu]" >&2
    exit 2
fi

IN="$1"
OUT="$2"
# --gpu accepted and ignored: ANTs registration here is CPU-based.

M=/N/scratch/atsubhas/brain-extraction-methods
PY="$M/envs/conda/bex-dl/bin/python"

NMT_DIR=/N/scratch/atsubhas/brain-extraction-datasets/macaque/NMT_v2/extracted_sym/NMT_v2.0_sym/NMT_v2.0_sym
REF_HEAD="$NMT_DIR/NMT_v2.0_sym.nii.gz"
REF_MASK="$NMT_DIR/NMT_v2.0_sym_brainmask.nii.gz"

if [ ! -f "$REF_HEAD" ] || [ ! -f "$REF_MASK" ]; then
    echo "RheMAP reference template not found: $REF_HEAD / $REF_MASK" >&2
    exit 3
fi

"$PY" - "$IN" "$OUT" "$REF_HEAD" "$REF_MASK" <<'PYEOF'
import sys
import ants

in_path, out_path, ref_head_path, ref_mask_path = sys.argv[1:5]

# Fixed = reference template head; moving = subject head. This matches the
# RheMAP skullstrip_subject direction (subject -> reference), then the mask is
# warped back with the inverse transform.
ref_head = ants.image_read(ref_head_path)
ref_mask = ants.image_read(ref_mask_path)
subj = ants.image_read(in_path)

# Register subject head to reference head. The RheMAP notebook uses an affine.
# We use affine + SyN (SyNRA) so the mask is plausible on real (non-template)
# subjects too; forward transforms map subject -> reference, so the mask in
# reference space is warped back to subject space with the inverse list.
reg = ants.registration(
    fixed=ref_head,
    moving=subj,
    type_of_transform="SyNRA",
    verbose=False,
)

# Warp reference brain mask into subject space using the inverse transforms.
mask_in_subj = ants.apply_transforms(
    fixed=subj,
    moving=ref_mask,
    transformlist=reg["invtransforms"],
    interpolator="nearestNeighbor",
    whichtoinvert=[True, False],
)

# Light dilation to avoid cutting into brain (RheMAP dilates the mask), then
# binarize. iMath MD dilates by N voxels with a box element.
mask_bin = ants.threshold_image(mask_in_subj, 0.5, 1e9, 1, 0)
mask_bin = ants.iMath(mask_bin, "MD", 1)
mask_bin = ants.threshold_image(mask_bin, 0.5, 1e9, 1, 0)

# Ensure the output shares the subject grid exactly.
mask_bin = ants.resample_image_to_target(
    mask_bin, subj, interp_type="nearestNeighbor"
)
mask_bin = ants.threshold_image(mask_bin, 0.5, 1e9, 1, 0)

ants.image_write(mask_bin, out_path)

import numpy as np
vox = int((mask_bin.numpy() > 0.5).sum())
print(f"RHEMAP_MASK_VOXELS={vox}")
if vox == 0:
    sys.exit(4)
PYEOF

echo "wrote $OUT"
