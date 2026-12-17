"""Build the human subject manifest (grg1) for the brain-extraction benchmark.

Emits results/human_subjects.tsv with columns:
    species  dataset  gt_tier  modality  subject_id  image_path  gt_path

Datasets:
  NFBS      T1w, manual (BEaST-initialized, 85/125 hand-edited)
  LPBA40    T1w, manual (pre-converted to nifti_native/)
  CC359     T1w, semi   (STAPLE silver standard)
  Mindboggle101  T1w, semi (brain mask derived from t1weighted_brain>0, holes filled)
  SynthStrip_eval  multi-modal, manual (image+mask per scan; CIM PET/CT ship mask only -> skipped)
Masks are thresholded at >0.5 by the harness.
"""
import glob, os, csv
D = "/mnt/grg_data/data/skullstripping_datasets"
rows = []  # (species, dataset, gt_tier, modality, subject_id, image_path, gt_path)

# --- NFBS ---
for sub in sorted(glob.glob(f"{D}/NFBS_Dataset/A*")):
    sid = os.path.basename(sub)
    img = [x for x in glob.glob(f"{sub}/*_T1w.nii.gz") if "brain" not in os.path.basename(x)]
    msk = glob.glob(f"{sub}/*_T1w_brainmask.nii.gz")
    if len(img) == 1 and len(msk) == 1:
        rows.append(("human", "NFBS", "manual", "T1w", f"NFBS_{sid}", img[0], msk[0]))

# --- LPBA40 (pre-converted) ---
for img in sorted(glob.glob(f"{D}/LPBA40/nifti_native/S*_T1w.nii.gz")):
    sid = os.path.basename(img).replace("_T1w.nii.gz", "")
    msk = img.replace("_T1w.nii.gz", "_mask.nii.gz")
    if os.path.exists(msk):
        rows.append(("human", "LPBA40", "manual", "T1w", f"LPBA40_{sid}", img, msk))

# --- CC359 ---
for img in sorted(glob.glob(f"{D}/CC359/Original/*.nii.gz")):
    base = os.path.basename(img).replace(".nii.gz", "")
    msk = f"{D}/CC359/STAPLE/{base}_staple.nii.gz"
    if os.path.exists(msk):
        rows.append(("human", "CC359", "semi", "T1w", f"CC359_{base}", img, msk))

# --- Mindboggle-101 (brain mask derived earlier as brainmask.nii.gz) ---
for sub in sorted(glob.glob(f"{D}/Mindboggle101/*_volumes/*/")):
    t1 = os.path.join(sub, "t1weighted.nii.gz")
    msk = os.path.join(sub, "brainmask.nii.gz")
    if os.path.exists(t1) and os.path.exists(msk):
        sid = "MB_" + os.path.basename(sub.rstrip("/"))
        rows.append(("human", "Mindboggle101", "semi", "T1w", sid, t1, msk))

# --- SynthStrip eval corpus (multi-modal, manual) ---
def ss_modality(scan_id):
    s = scan_id.lower()
    for key, mod in [("_t1", "T1w"), ("t1w", "T1w"), ("mprage", "T1w"),
                     ("_t2", "T2w"), ("flair", "FLAIR"), ("_pd", "PDw"), ("pdw", "PDw"),
                     ("mra", "MRA"), ("dwi", "DWI"), ("epi", "EPI"), ("asl", "EPI"),
                     ("pet", "PET"), ("_ct", "CT"), ("infant", "T1w"), ("qt1", "qT1")]:
        if key in s:
            return mod
    return "other"
for sub in sorted(glob.glob(f"{D}/SynthStrip_eval/synthstrip_data_v1.5/*/")):
    img = os.path.join(sub, "image.nii.gz"); msk = os.path.join(sub, "mask.nii.gz")
    if os.path.exists(img) and os.path.exists(msk):   # CIM PET/CT lack image -> skipped
        sid = os.path.basename(sub.rstrip("/"))
        rows.append(("human", "SynthStrip", "manual", ss_modality(sid), f"SS_{sid}", img, msk))

# --- TCGA-GBM (pathology: tumor-bearing brains; GT = t1 SSFinal-derived, semi) ---
for sub in sorted(glob.glob(f"{D}/TCGA/TCGA-*/")):
    t1 = glob.glob(f"{sub}/*_t1_LPS_rSRI.nii.gz")
    msk = os.path.join(sub, "brainmask.nii.gz")
    if t1 and os.path.exists(msk):
        sid = "TCGA_" + os.path.basename(sub.rstrip("/"))
        rows.append(("human", "TCGA", "semi", "T1w", sid, t1[0], msk))

out = "/home/athshah/mammalian-brain-extraction-review/benchmark/results/human_subjects.tsv"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["species", "dataset", "gt_tier", "modality", "subject_id", "image_path", "gt_path"])
    w.writerows(rows)

from collections import Counter
print("manifest:", out, "  total:", len(rows))
for k, v in sorted(Counter(r[1] for r in rows).items()):
    print(f"  {k}: {v}")
print("modality:", dict(Counter(r[3] for r in rows)))
