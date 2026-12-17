"""Interpolation ceiling of the SO(3) rotation battery: for every battery subject, round-trip the ground-truth mask
through each of the 12 battery rotations (harness `orient.resample_control_dice`, voxel space as in the sweep) and
record the self-Dice. A perfect extractor can score no higher than this, so any battery failure (Dice < 0.8) far
below the ceiling is the method's, not the resampling's. Also records voxel size / anisotropy of each image, because
a voxel-space rotation of an anisotropic grid is a shear in physical space.

Inputs  benchmark/protocol/battery5_subjects.tsv, manifests (common.load_manifests, incl. na216_T2w)
Output  out/so3_ceiling_v2.csv (species, dataset, subject, angle_deg, ceiling_dice, dx, dy, dz, anisotropy)
Usage: python so3_ceiling.py [--jobs 16]
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as C

sys.path.insert(0, str(C.HARNESS))
import orient  # noqa: E402

SEED, N_SO3 = 12345, 12  # as the sweep: run_method.py --seed 12345, 12 non-identity SO(3) rotations


def one(job):
    import nibabel as nib
    sp, ds, s, img_path, gt_path = job
    img = nib.load(img_path)
    gt = np.asanyarray(nib.load(gt_path).dataobj).reshape(img.shape[:3]) > 0.5
    z = [float(v) for v in img.header.get_zooms()[:3]]
    out = []
    for angle, rot in orient.sampled_so3_rotations(seed=SEED, n=N_SO3):
        if angle == 0.0:
            continue
        d = orient.resample_control_dice(img, rot, control_mask=gt)
        out.append(dict(species=sp, dataset=ds, subject=s, angle_deg=round(angle, 1), ceiling_dice=round(float(d), 5),
                        dx=z[0], dy=z[1], dz=z[2], anisotropy=round(max(z) / min(z), 3)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    man = C.load_manifests(include_t2w=False)
    jobs = []
    for r in csv.DictReader(open(C.BATTERY_SUBJECTS, newline=""), delimiter="\t"):
        k = (r["species"].strip(), r["dataset"].strip(), r["subject_id"].strip())
        m = man.get(k)
        if m and m["gt_path"]:
            jobs.append((*k, m["image_path"], m["gt_path"]))
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for res in ex.map(one, jobs):
            rows += res
    C.write_csv(C.OUT_DEFAULT / "so3_ceiling_v2.csv", rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby(["species", "dataset"]).agg(n=("subject", "nunique"), ceiling_min=("ceiling_dice", "min"),
                                                ceiling_median=("ceiling_dice", "median"),
                                                aniso_max=("anisotropy", "max")).round(3).to_string())


if __name__ == "__main__":
    main()
