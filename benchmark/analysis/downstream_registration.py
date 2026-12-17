"""Downstream consequence of the brain mask (PROTOCOL §9, EXECUTION_PLAN 5.2): normalisation + label transfer.

For each subject s of a labelled human dataset and each mask source k (k = gt, or a method with a saved mask):
  1. brain_sk = T1_s x mask_k                                                 (native space)
  2. antsRegistration brain_sk -> MNI152 template brain (Rigid + Affine + SyN, fixed parameters below,
     deterministic: Regular sampling, --random-seed, ITK threads capped)        -> forward/inverse transforms
  3. label transfer, scored against s's manual labels in native space:
     loo  (primary): atlas_{-s} = majority vote, in MNI space, of the OTHER subjects' manual labels pushed to MNI
          through their GT-mask registrations; atlas_{-s} is pulled back to s through registration (s, k);
          per-label Dice vs manual labels of s. Needs the GT registrations of the whole dataset first.
     self (smoke test only): atlas = s's own labels pushed to MNI through (s, gt), pulled back through (s, k);
          isolates the effect of mask k on the round trip; never used for reported numbers.
  4. reference consistency: s's labels pushed to MNI through (s, k) vs through (s, gt): per-label Dice in MNI.
  5. brain-volume error: |V(mask_k) - V(GT)| / V(GT) x 100 (native, mm^3).
The GT-mask run is the reference (difference k - gt per subject is the downstream effect).

Inputs
  manifests (T1 = image_path, GT = gt_path); saved masks --masks/<species>/<dataset>/<method>/<subject>.nii.gz
  labels  Mindboggle101: ~/bex_data/human/Mindboggle101_labels/<group>/<subject>/labels.DKT31.manual.nii.gz
          (31 DKT cortical labels per hemisphere; staged from quartz /N/project/grg_data/.../Mindboggle101)
          LPBA40: --lpba-labels DIR with S01.label.nii.gz ... (56 structures, native space). NOT on grg1 or quartz:
          needs the LONI LPBA40 delineation-space release + the shipped *.delineation.to.native.air transforms.
  template ~/.cache/templateflow/tpl-MNI152NLin2009cAsym res-1 T1w x desc-brain_mask
Outputs (--work DIR for transforms/warped images; --out for tables)
  downstream_registrations.csv  per (dataset, subject, source): status, wall_s, cpu_s, threads, transform paths
  downstream.csv                per (dataset, subject, source, atlas_mode): mean label Dice (native), per-dataset label
                                count, reference-consistency Dice (MNI), volume error %, delta vs gt
  downstream_labels.csv         per-label Dice (long format)
CPU: each registration uses --threads ITK threads (default 2); --jobs registrations in parallel (default 1).

Usage:
  python downstream_registration.py --datasets Mindboggle101 --subjects MB_OASIS-TRT-20-1 --sources gt,fsl_bet \
      --atlas-mode self [--masks DIR] [--work DIR] [--threads 2] [--jobs 1]
"""
from __future__ import annotations

import argparse
import glob
import os
import resource
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import common as C

ANTS = Path(os.environ.get("ANTSPATH", str(Path.home() / "miniconda3/envs/bex-ants/bin")))
TPL = Path.home() / ".cache/templateflow/tpl-MNI152NLin2009cAsym"
TPL_T1 = TPL / "tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
TPL_MASK = TPL / "tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz"
MB_LABELS = C.DATA / "human" / "Mindboggle101_labels"
SEED = 1
# Fixed registration parameters (antsRegistrationSyN.sh 's' defaults, Regular sampling for determinism)
REG_ARGS = [
    "--dimensionality", "3", "--float", "1", "--collapse-output-transforms", "1",
    "--interpolation", "Linear", "--use-histogram-matching", "0", "--winsorize-image-intensities", "[0.005,0.995]",
    "--random-seed", str(SEED), "--verbose", "1",
]


def stages(fixed, moving):
    return [
        "--initial-moving-transform", f"[{fixed},{moving},1]",
        "--transform", "Rigid[0.1]", "--metric", f"MI[{fixed},{moving},1,32,Regular,0.25]",
        "--convergence", "[1000x500x250x100,1e-6,10]", "--shrink-factors", "8x4x2x1",
        "--smoothing-sigmas", "3x2x1x0vox",
        "--transform", "Affine[0.1]", "--metric", f"MI[{fixed},{moving},1,32,Regular,0.25]",
        "--convergence", "[1000x500x250x100,1e-6,10]", "--shrink-factors", "8x4x2x1",
        "--smoothing-sigmas", "3x2x1x0vox",
        "--transform", "SyN[0.1,3,0]", "--metric", f"CC[{fixed},{moving},1,4]",
        "--convergence", "[100x70x50x20,1e-6,10]", "--shrink-factors", "8x4x2x1",
        "--smoothing-sigmas", "3x2x1x0vox",
    ]


def labels_path(dataset, subject, lpba_dir):
    if dataset == "Mindboggle101":
        name = subject[3:] if subject.startswith("MB_") else subject
        hits = glob.glob(str(MB_LABELS / "*" / name / "labels.DKT31.manual.nii.gz"))
        return hits[0] if hits else None
    if dataset == "LPBA40" and lpba_dir:
        sid = subject.split("_")[-1]
        p = Path(lpba_dir) / f"{sid}.label.nii.gz"
        return str(p) if p.exists() else None
    return None


def run(cmd, env):
    t0 = time.time()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return p, time.time() - t0, cpu


def ants_env(threads):
    return dict(os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(threads), ANTS_RANDOM_SEED=str(SEED),
                OMP_NUM_THREADS=str(threads))


def template_brain(work):
    import nibabel as nib
    out = work / "template_brain.nii.gz"
    if not out.exists():
        t, m = nib.load(TPL_T1), nib.load(TPL_MASK)
        d = np.asanyarray(t.dataobj).astype(np.float32) * (np.asanyarray(m.dataobj) > 0.5)
        nib.save(nib.Nifti1Image(d, t.affine), out)
    return out


def skullstrip(t1, mask, out):
    import nibabel as nib
    ti, mi = nib.load(t1), nib.load(mask)
    if ti.shape[:3] != mi.shape[:3]:
        raise ValueError(f"mask grid {mi.shape} != image grid {ti.shape}")
    d = np.asanyarray(ti.dataobj).astype(np.float32)
    if d.ndim == 4:
        d = d[..., 0]
    d = d * (np.asanyarray(mi.dataobj) > 0.5)
    nib.save(nib.Nifti1Image(d, ti.affine), out)


def register(job, work, threads, fixed):
    ds, s, src, t1, mask = job
    d = work / ds / s / src
    d.mkdir(parents=True, exist_ok=True)
    pre = d / "reg_"
    aff, warp, inv = Path(f"{pre}0GenericAffine.mat"), Path(f"{pre}1Warp.nii.gz"), Path(f"{pre}1InverseWarp.nii.gz")
    row = dict(dataset=ds, subject=s, source=src, threads=threads, affine=str(aff), warp=str(warp),
               inverse_warp=str(inv), mask=mask)
    if aff.exists() and warp.exists() and inv.exists():
        row.update(status="ok_cached")
        return row
    try:
        brain = d / "brain.nii.gz"
        skullstrip(t1, mask, brain)
        cmd = [str(ANTS / "antsRegistration")] + REG_ARGS + stages(fixed, brain) + \
              ["--output", f"[{pre},{pre}Warped.nii.gz]"]
        p, wall, cpu = run(cmd, ants_env(threads))
        row.update(wall_s=wall, cpu_s=cpu, status="ok" if p.returncode == 0 and warp.exists() else
                   f"failed rc={p.returncode}: {p.stderr[-200:]}")
        (d / "ants.log").write_text(p.stdout[-20000:] + "\n" + p.stderr[-20000:])
    except Exception as e:
        row.update(status=f"error: {str(e)[:200]}")
    return row


def apply(inp, ref, transforms, out, threads, interp="GenericLabel"):
    # write to a private name, then rename: concurrent scoring tasks may produce the same GT label map
    out = Path(out)
    tmp = out.with_name(f".{os.getpid()}_{out.name}")
    cmd = [str(ANTS / "antsApplyTransforms"), "-d", "3", "-i", str(inp), "-r", str(ref), "-o", str(tmp),
           "-n", interp] + sum([["-t", t] for t in transforms], [])
    p, _, _ = run(cmd, ants_env(threads))
    if p.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(p.stderr[-300:])
    os.replace(tmp, out)


def to_mni(reg, inp, out, threads, fixed):
    apply(inp, fixed, [reg["warp"], reg["affine"]], out, threads)


def to_native(reg, inp, ref, out, threads):
    apply(inp, ref, [f"[{reg['affine']},1]", reg["inverse_warp"]], out, threads)


def label_dice(a, b, labels):
    out = {}
    for l in labels:
        x, y = a == l, b == l
        s = x.sum() + y.sum()
        if s:
            out[int(l)] = 2 * (x & y).sum() / s
    return out


def majority(arrs):
    """Voxel-wise mode of label volumes (ties -> lowest label), memory-light."""
    labs = np.unique(np.concatenate([np.unique(a) for a in arrs]))
    best = np.zeros(arrs[0].shape, np.int32)
    cnt = np.zeros(arrs[0].shape, np.int16)
    for l in labs:
        c = sum((a == l).astype(np.int16) for a in arrs)
        upd = c > cnt
        best[upd], cnt[upd] = l, c[upd]
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="Mindboggle101,LPBA40")
    ap.add_argument("--subjects", default="", help="comma list (default: all labelled subjects)")
    ap.add_argument("--sources", default="", help="comma list: gt and/or method ids (default: gt + every saved mask)")
    ap.add_argument("--masks", default=str(C.MASKS))
    ap.add_argument("--lpba-labels", default="", help="dir with S01.label.nii.gz ... (native space)")
    ap.add_argument("--work", default=str(Path.home() / "bex_results" / "downstream"))
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--atlas-mode", choices=["loo", "self"], default="loo")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--register-only", action="store_true")
    ap.add_argument("--cleanup", action="store_true",
                    help="after scoring a method source, delete its warps/warped images (~180 MB per registration); "
                         "gt transforms are kept (needed by every loo atlas)")
    ap.add_argument("--score-subjects", default="", dest="score_subjects",
                    help="comma list: score only these target subjects (one Slurm task per subject); every labelled "
                         "subject's cached GT registration still feeds the loo atlas; never registers (uncached "
                         "registrations are skipped and listed)")
    a = ap.parse_args()
    import nibabel as nib
    work, out = Path(a.work).expanduser(), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    fixed = template_brain(work)
    man = C.load_manifests()
    want_ds = set(a.datasets.split(","))
    want_s = set(filter(None, a.subjects.split(",")))
    want_src = set(filter(None, a.sources.split(",")))
    masks = Path(a.masks).expanduser()
    subj, jobs = {}, []
    for (sp, ds, s), r in sorted(man.items()):
        if sp != "human" or ds not in want_ds or (want_s and s not in want_s) or s == "MB_Colin27-1":
            continue
        lab = labels_path(ds, s, a.lpba_labels)
        if not lab:
            continue
        subj[(ds, s)] = dict(t1=r["image_path"], gt=r["gt_path"], labels=lab)
        srcs = {"gt": r["gt_path"]}
        for mp in glob.glob(str(masks / sp / ds / "*" / f"{s}.nii.gz")):
            srcs[C.norm_method(Path(mp).parent.name)] = mp
        for src, mp in sorted(srcs.items()):
            if want_src and src not in want_src:
                continue
            jobs.append((ds, s, src, r["image_path"], mp))
    score = set(filter(None, a.score_subjects.split(",")))
    if score:
        def cached(j):
            d = work / j[0] / j[1] / j[2]
            return all((d / f).exists() for f in ("reg_0GenericAffine.mat", "reg_1Warp.nii.gz",
                                                  "reg_1InverseWarp.nii.gz"))
        want = [j for j in jobs if j[2] == "gt" or j[1] in score]
        jobs = [j for j in want if cached(j)]
        for j in want:
            if not cached(j):
                print(f"  not registered yet (skipped): {j[0]} {j[1]} {j[2]}")
    print(f"labelled subjects: {len(subj)}; registrations to run/check: {len(jobs)}")
    if not jobs:
        print("nothing to do (labels or masks missing)")
        return
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        regs = list(ex.map(lambda j: register(j, work, a.threads, fixed), jobs))
    for r in regs:
        print(f"  {r['dataset']} {r['subject']} {r['source']}: {r['status']} wall={C.fmt(r.get('wall_s', ''))}s "
              f"cpu={C.fmt(r.get('cpu_s', ''))}s")
    prev = out / "downstream_registrations.csv"
    old = {(r["dataset"], r["subject"], r["source"]): r for r in C.read_csv(prev)} if prev.exists() else {}
    for r in regs:
        k = (r["dataset"], r["subject"], r["source"])
        if r["status"] == "ok_cached" and k in old:
            r.update({kk: old[k].get(kk, "") for kk in ("wall_s", "cpu_s")})
        old[k] = r
    C.write_csv(prev, list(old.values()))
    if a.register_only:
        return
    ok = {(r["dataset"], r["subject"], r["source"]): r for r in regs if r["status"].startswith("ok")}
    # every subject's labels in MNI through its GT registration (for loo atlases and the consistency reference)
    mni_gt = {}
    for (ds, s), info in subj.items():
        reg = ok.get((ds, s, "gt"))
        if reg is None:
            continue
        o = work / ds / s / "gt" / "labels_mni.nii.gz"
        if not o.exists():
            to_mni(reg, info["labels"], o, a.threads, fixed)
        mni_gt[(ds, s)] = o
    rows, lrows = [], []
    for (ds, s, src), reg in sorted(ok.items()):
        if score and s not in score:
            continue
        info = subj[(ds, s)]
        lab_img = nib.load(info["labels"])
        lab = np.asanyarray(lab_img.dataobj).astype(np.int32)
        labels = [l for l in np.unique(lab) if l != 0]
        d = work / ds / s / src
        if a.atlas_mode == "self":
            atlas = mni_gt.get((ds, s))
        else:
            others = [p for (dd, ss), p in mni_gt.items() if dd == ds and ss != s]
            atlas = d.parent / "atlas_loo_mni.nii.gz"
            if others and not atlas.exists():
                arrs = [np.asanyarray(nib.load(p).dataobj).astype(np.int32) for p in others]
                ref = nib.load(others[0])
                nib.save(nib.Nifti1Image(majority(arrs), ref.affine), atlas)
            atlas = atlas if others else None
        row = dict(dataset=ds, subject=s, source=src, atlas_mode=a.atlas_mode, n_labels=len(labels))
        gm = np.asanyarray(nib.load(info["gt"]).dataobj) > 0.5
        mk = np.asanyarray(nib.load(reg["mask"]).dataobj) > 0.5
        row["vol_err_pct"] = abs(int(mk.sum()) - int(gm.sum())) / gm.sum() * 100
        if atlas is not None:
            nat = d / f"atlas_{a.atlas_mode}_native.nii.gz"
            to_native(reg, atlas, info["t1"], nat, a.threads)
            pred = np.asanyarray(nib.load(nat).dataobj).astype(np.int32)
            ld = label_dice(pred, lab, labels)
            row["label_dice_mean"] = float(np.mean(list(ld.values()))) if ld else np.nan
            for l, v in ld.items():
                lrows.append(dict(dataset=ds, subject=s, source=src, atlas_mode=a.atlas_mode, label=l, dice=v))
        if (ds, s) in mni_gt:
            o = d / "labels_mni.nii.gz"
            if not o.exists():
                to_mni(reg, info["labels"], o, a.threads, fixed)
            A = np.asanyarray(nib.load(o).dataobj).astype(np.int32)
            B = np.asanyarray(nib.load(mni_gt[(ds, s)]).dataobj).astype(np.int32)
            cd = label_dice(A, B, labels)
            row["consistency_dice_mni_vs_gt"] = float(np.mean(list(cd.values()))) if cd else np.nan
        rows.append(row)
        if a.cleanup and src != "gt":
            for f in ("reg_1Warp.nii.gz", "reg_1InverseWarp.nii.gz", "reg_Warped.nii.gz", "brain.nii.gz",
                      "labels_mni.nii.gz", f"atlas_{a.atlas_mode}_native.nii.gz"):
                (d / f).unlink(missing_ok=True)
    base = {(r["dataset"], r["subject"]): r for r in rows if r["source"] == "gt"}
    for r in rows:
        b = base.get((r["dataset"], r["subject"]))
        if b and "label_dice_mean" in r and "label_dice_mean" in b:
            r["delta_label_dice_vs_gt"] = r["label_dice_mean"] - b["label_dice_mean"]
    C.write_csv(out / f"downstream{'_selftest' if a.atlas_mode == 'self' else ''}.csv", rows)
    C.write_csv(out / f"downstream_labels{'_selftest' if a.atlas_mode == 'self' else ''}.csv", lrows)


if __name__ == "__main__":
    main()
