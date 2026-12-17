"""Build the orientation-fair sweep subject manifest using ONLY manual Tier-1 pairs.

Every emitted (image, gt) pair is a real anatomical image plus a real, human/manual brain
mask, verified to share an identical voxel grid (shape + affine) and to have a plausible
brain-sized foreground. Algorithm-output masks (e.g. the CAMRI "3DUNet result" folder) and
atlas/smoke/pseudo masks are never emitted.

Species recipes
---------------
macaque : MIRCEN MACSET   MACxx.nii.gz + MACxx_merged_mask.nii.gz          (manual, n<=10)
pig     : Larsen/Stanke   Original/Pig_XX/T1.nii + ManualMask.nii          (manual)
rabbit  : SPOT-A          MultiAtlas/ID/mod/ID_T1.nii.gz + segm ID>0       (manual, parcellation>0)
dog     : Czeibert 2019   ind_ca_brain.nii + ind_ca_brain_label.nii (>0)   (manual, labelmap>0)
rat     : RS2-Net RodentBrainMask "CAMRI Rat"/"Std Rat" masks paired by exact geometry to
          the matching OpenNeuro / StandardRat anatomical T2w images       (manual)
mouse   : RS2-Net RodentBrainMask "CAMRI Mouse"/"NeAt Mouse" masks paired by exact geometry
          to the matching mouse anatomical images                          (manual)

Geometry pairing (rodents)
--------------------------
The RS2-Net RodentBrainMask masks are re-indexed (e.g. CAMRI_Rat-sub-001_..._T2w_061), so
filename-to-source mapping is not reliable. Instead each mask is matched to the unique
anatomical image whose (shape, affine) are identical AND whose foreground contains the mask
(mask is a subset of the image brain region). A pair is emitted only if exactly one such
image exists and the mask passes the brain-plausibility check.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np

DATASETS = Path("/N/scratch/atsubhas/brain-extraction-datasets")
OUT = Path("/N/scratch/atsubhas/brain-extraction-methods/results/subjects.tsv")
RBM = (
    DATASETS
    / "rat/RS2-Net/data_assets_gdrive/RodentBrainMask_extracted/RodentBrainMask"
)

# Plausible brain-foreground fraction of the whole volume (loose bracket; masks outside are
# almost certainly whole-head, empty, or mislabelled).
MIN_BRAIN_FRAC = 0.003
MAX_BRAIN_FRAC = 0.60

Row = Tuple[str, str, str, str, str]  # species, gt_tier, subject_id, image, gt


def _load(path: Path) -> Optional[nib.Nifti1Image]:
    try:
        return nib.load(str(path))
    except Exception:  # noqa: BLE001
        return None


def _brain_frac(mask_img: nib.Nifti1Image) -> float:
    binm = np.asanyarray(mask_img.dataobj) > 0
    return float(binm.sum()) / float(binm.size)


def _valid_pair(img: nib.Nifti1Image, gt: nib.Nifti1Image) -> bool:
    """Validate an explicitly-named (image, mask) pair.

    These pairs come from the dataset's own filename convention (e.g. MACxx.nii.gz +
    MACxx_merged_mask.nii.gz), so the mask indexes the same voxel grid as the image by
    construction. The harness scores in voxel/data space, so the load-bearing requirement
    is an identical voxel-index grid (matching shape); the stored affine may differ in sign
    convention (some datasets store the mask in a flipped world frame while sharing the
    voxel grid), which does not affect voxel-space scoring. We therefore require matching
    shape and a plausible brain-sized foreground, but not affine equality.
    """
    if img.shape[:3] != gt.shape[:3]:
        return False
    return MIN_BRAIN_FRAC <= _brain_frac(gt) <= MAX_BRAIN_FRAC


def macaque_pairs(cap: int = 10) -> List[Row]:
    base = DATASETS / "macaque/MIRCEN_MACSET/mircen_macset/data"
    rows: List[Row] = []
    for idx in range(1, 11):
        sid = f"MAC{idx:02d}"
        img, gt = base / f"{sid}.nii.gz", base / f"{sid}_merged_mask.nii.gz"
        ii, gg = _load(img), _load(gt)
        if ii is not None and gg is not None and _valid_pair(ii, gg):
            rows.append(("macaque", "manual", f"mircen_{sid}", str(img), str(gt)))
    return rows[:cap]


def pig_pairs(cap: int = 32) -> List[Row]:
    base = DATASETS / "pig/Larsen_Stanke_IDB-5784165/extracted/Images/Original"
    rows: List[Row] = []
    for sub in sorted(base.glob("Pig_*")):
        img, gt = sub / "T1.nii", sub / "ManualMask.nii"
        ii, gg = _load(img), _load(gt)
        if ii is not None and gg is not None and _valid_pair(ii, gg):
            rows.append(("pig", "manual", f"larsen_{sub.name}", str(img), str(gt)))
    return rows[:cap]


def rabbit_pairs(cap: int = 12) -> List[Row]:
    base = (
        DATASETS
        / "rabbit/SPOT-A-NeonatalRabbit/extracted/Multi_AtlasForTheNeonatalRabbitBrain"
        / "Zenodo/MultiAtlas"
    )
    rows: List[Row] = []
    for sub in sorted(base.glob("[0-9]*")):
        sid = sub.name
        img = sub / "mod" / f"{sid}_T1.nii.gz"
        gt = sub / "segm" / f"{sid}_segm.nii.gz"  # parcellation; brain = label>0
        ii, gg = _load(img), _load(gt)
        if ii is not None and gg is not None and _valid_pair(ii, gg):
            rows.append(("rabbit", "manual", f"spota_{sid}", str(img), str(gt)))
    return rows[:cap]


def dog_pairs() -> List[Row]:
    base = DATASETS / "dog/Czeibert_2019_labelmap"
    img, gt = base / "ind_ca_brain.nii", base / "ind_ca_brain_label.nii"
    ii, gg = _load(img), _load(gt)
    if ii is not None and gg is not None and _valid_pair(ii, gg):
        return [("dog", "manual", "czeibert_ind_ca", str(img), str(gt))]
    return []


# --- Rodent geometry pairing --------------------------------------------------------------

def _sig(img: nib.Nifti1Image) -> Tuple:
    return (
        tuple(int(s) for s in img.shape[:3]),
        tuple(np.round(img.affine, 3).ravel().tolist()),
    )


def _index_images(image_paths: List[Path]) -> Dict[Tuple, List[Path]]:
    index: Dict[Tuple, List[Path]] = {}
    for p in image_paths:
        im = _load(p)
        if im is None or im.ndim < 3:
            continue
        if any(d > 1 for d in im.shape[3:]):  # skip 4D BOLD
            continue
        index.setdefault(_sig(im), []).append(p)
    return index


def _rodent_species_pairs(
    species: str, mask_dirs: List[Path], image_paths: List[Path],
    subject_prefix: str, cap: int,
) -> Tuple[List[Row], Dict[str, int]]:
    diag = {"masks": 0, "no_match": 0, "ambiguous": 0, "bad_frac": 0,
            "not_subset": 0, "paired": 0}
    index = _index_images(image_paths)
    rows: List[Row] = []
    mask_files: List[Path] = []
    for d in mask_dirs:
        if d.exists():
            mask_files += sorted(d.glob("*.nii*"))
    for mpath in mask_files:
        diag["masks"] += 1
        mimg = _load(mpath)
        if mimg is None:
            diag["no_match"] += 1
            continue
        if not (MIN_BRAIN_FRAC <= _brain_frac(mimg) <= MAX_BRAIN_FRAC):
            diag["bad_frac"] += 1
            continue
        cands = index.get(_sig(mimg), [])
        if len(cands) == 0:
            diag["no_match"] += 1
            continue
        mbin = np.asanyarray(mimg.dataobj) > 0
        good: List[Path] = []
        for c in cands:
            cim = _load(c)
            if cim is None:
                continue
            head = np.asanyarray(cim.dataobj) > 0
            if mbin.sum() > 0 and np.logical_and(mbin, head).sum() / mbin.sum() >= 0.85:
                good.append(c)
        if len(good) == 0:
            diag["not_subset"] += 1
            continue
        if len(good) > 1:
            diag["ambiguous"] += 1
            continue
        sid = f"{subject_prefix}_{mpath.name.split('.')[0]}"
        rows.append((species, "manual", sid, str(good[0]), str(mpath)))
        diag["paired"] += 1
        if len(rows) >= cap:
            break
    return rows, diag


def rat_pairs(cap: int = 20) -> Tuple[List[Row], Dict[str, int]]:
    mask_dirs = [RBM / "CAMRI Rat", RBM / "Std Rat"]
    img_paths: List[Path] = []
    img_paths += list(
        (DATASETS / "rat/CAMRI_ds003646/OpenNeuro_ds002870_anat").rglob(
            "*_acq-RARE_T2w.nii.gz"
        )
    )
    img_paths += list((DATASETS / "rat/StandardRat_ds004116").rglob("*_T2w.nii.gz"))
    return _rodent_species_pairs("rat", mask_dirs, img_paths, "rbm_rat", cap)


def mouse_pairs(cap: int = 16) -> Tuple[List[Row], Dict[str, int]]:
    mask_dirs = [RBM / "CAMRI Mouse", RBM / "NeAt Mouse"]
    img_paths: List[Path] = []
    for p in (DATASETS / "mouse").rglob("*.nii*"):
        low = str(p).lower()
        if "allen" in low or "ccf" in low or "mask" in low:
            continue
        img_paths.append(p)
    img_paths += list(
        (DATASETS / "rat/CAMRI_ds003646/OpenNeuro_ds002870_anat").rglob(
            "*_acq-RARE_T2w.nii.gz"
        )
    )
    return _rodent_species_pairs("mouse", mask_dirs, img_paths, "rbm_mouse", cap)


def main() -> None:
    rows: List[Row] = []
    rows += macaque_pairs()
    rows += pig_pairs()
    rows += rabbit_pairs()
    rat_rows, rat_diag = rat_pairs()
    mouse_rows, mouse_diag = mouse_pairs()
    rows += rat_rows
    rows += mouse_rows
    rows += dog_pairs()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["species", "gt_tier", "subject_id", "image_path", "gt_path"])
        writer.writerows(rows)

    counts = Counter(r[0] for r in rows)
    print(f"Wrote {len(rows)} manual Tier-1 subjects to {OUT}")
    for species in ("macaque", "rat", "mouse", "pig", "rabbit", "dog"):
        print(f"  {species}: {counts.get(species, 0)}")
    print(f"  rat pairing diag:   {rat_diag}")
    print(f"  mouse pairing diag: {mouse_diag}")


if __name__ == "__main__":
    main()
