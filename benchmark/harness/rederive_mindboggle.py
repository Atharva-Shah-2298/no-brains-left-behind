"""Re-derive Mindboggle-101 brain masks to match an EXTRACTION convention.

The original masks were t1weighted_brain>0 (tissue-only, tight: no CSF/dura rim), which
systematically under-scored otherwise-good extractor masks (QC: 42/61 GT-suspect cells
were Mindboggle). This re-derives a slightly looser "brain + immediate CSF rim" mask:
    fill holes -> binary closing -> dilation (~DIL voxels ~= mm at 1mm iso) -> largest CC -> fill.
The original tight mask is preserved as brainmask_tight.nii.gz; the new one overwrites
brainmask.nii.gz (the manifest path), so no manifest change is needed.
"""
import glob, os, sys
import numpy as np
import nibabel as nib
from scipy import ndimage

BASE = "/mnt/grg_data/data/skullstripping_datasets/Mindboggle101"
DIL = int(sys.argv[1]) if len(sys.argv) > 1 else 2  # dilation iterations (~mm at 1mm iso)
st = ndimage.generate_binary_structure(3, 1)

n = 0
for sub in sorted(glob.glob(f"{BASE}/*_volumes/*/")):
    brain = os.path.join(sub, "t1weighted_brain.nii.gz")
    cur = os.path.join(sub, "brainmask.nii.gz")
    if not os.path.exists(brain):
        continue
    # back up the tight mask once
    tight = os.path.join(sub, "brainmask_tight.nii.gz")
    if os.path.exists(cur) and not os.path.exists(tight):
        os.replace(cur, tight)
    im = nib.load(brain)
    m = np.asanyarray(im.dataobj) > 0
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_closing(m, st, iterations=2)
    m = ndimage.binary_dilation(m, st, iterations=DIL)
    lab, k = ndimage.label(m)
    if k > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(m)
    out = nib.Nifti1Image(m.astype("uint8"), im.affine, im.header)
    out.set_data_dtype("uint8")
    nib.save(out, cur)
    n += 1
print(f"re-derived {n} Mindboggle masks (dilation={DIL} voxels); tight originals kept as *_tight.nii.gz")
