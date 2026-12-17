"""Box 1 "What is the brain?": GT-convention analysis per dataset and species (EXECUTION_PLAN 5.3).

Inputs
  manifests (~/bex_data/...) for GT paths; out/cells_v2.csv from aggregate_v2.py (pred/GT ratios; optional);
  saved masks ~/bex_results/masks/<species>/<dataset>/<method>/<subject>.nii.gz (optional, for exact re-scoring);
  convention-specific files:
    Mindboggle101  <subject dir>/brainmask.nii.gz (re-derived, dilated = harness GT) and brainmask_tight.nii.gz
    MRBrainS18     <subject dir>/segm.nii.gz (manual labels 1-10; 5 = extracerebral CSF) and derived_brainmask.nii.gz
                   (union of labels = the ICV-convention GT used by the sweep, PROTOCOL §10)
    marmoset na216 masks_qcpending/sub-NNN/sub-NNN_desc-{noshell,withshell,atlasunion}_mask.nii.gz (pseudo-GT v2)
    dog czeibert   masks/ind_ca_label_union.nii.gz (label union) vs the closed envelope GT
Outputs (--out, default benchmark/analysis/out/)
  conventions_gt_volume.csv       per species x dataset: n, GT volume ml median/IQR/min/max, tier, convention
  conventions_icv_proxy.csv       per subject, where a second convention exists: vol A, vol B, ratio, Dice(A,B)
                                  (Mindboggle tight vs re-derived; MRBrainS18 brain-only vs ICV; marmoset noshell vs
                                  withshell vs atlas union; dog label union vs envelope)
  conventions_pred_gt_ratio.csv   per species x dataset x family x method: pred/GT volume ratio median/IQR,
                                  share over-inclusive (>1.05) / under-inclusive (<0.95), ok cells only
  conventions_rescore.csv         per method x subject on convention datasets with saved masks: Dice against each
                                  alternative GT (exact); Mindboggle falls back to sharp bounds from raw Dice when no
                                  mask was saved (as harness/mindboggle_convention_v2.py)
  figures/box1_gt_volume.{png,pdf}, box1_pred_gt_ratio.{png,pdf}, box1_convention_shift.{png,pdf}  (figure stubs)
Partial data: every table is written from whatever exists; missing inputs are reported, never imputed.

Usage: python conventions_v2.py [--out DIR] [--masks DIR] [--max-per-dataset N]
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

import common as C


def load_bin(p):
    import nibabel as nib
    im = nib.load(p)
    return np.asanyarray(im.dataobj) > 0.5, im


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


def gt_volumes(man, out, max_per):
    cache = out / "gt_volumes_cache.csv"
    have = {}
    if cache.exists():
        have = {r["gt_path"]: float(r["gt_ml"]) for r in C.read_csv(cache)}
    per_ds = defaultdict(int)
    rows = []
    for (sp, ds, s), r in sorted(man.items()):
        p = r["gt_path"]
        if max_per and per_ds[(sp, ds)] >= max_per:
            continue
        if p not in have:
            if not os.path.exists(p):
                continue
            m, im = load_bin(p)
            have[p] = float(m.sum() * np.prod(im.header.get_zooms()[:3]) / 1000)
        per_ds[(sp, ds)] += 1
        rows.append(dict(species=sp, dataset=ds, subject=s, gt_tier=r.get("gt_tier", ""), gt_ml=have[p], gt_path=p))
    C.write_csv(cache, [dict(gt_path=k, gt_ml=v) for k, v in sorted(have.items())], ["gt_path", "gt_ml"])
    agg = defaultdict(list)
    for r in rows:
        agg[(r["species"], r["dataset"], r["gt_tier"])].append(r["gt_ml"])
    out_rows = []
    for (sp, ds, tier), v in sorted(agg.items()):
        v = np.array(v)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        out_rows.append(dict(species=sp, dataset=ds, gt_tier=tier, convention=C.CONVENTION.get(ds, "brain"),
                             n=len(v), gt_ml_median=med, gt_ml_q1=q1, gt_ml_q3=q3, gt_ml_min=v.min(),
                             gt_ml_max=v.max(), cbrt_gt_mm=(med * 1000) ** (1 / 3)))
    return out_rows, rows


def alt_gts(man):
    """{(species, dataset, subject): {name: path}} of alternative-convention masks that exist on disk."""
    alts = defaultdict(dict)
    for (sp, ds, s), r in man.items():
        g = r["gt_path"]
        d = os.path.dirname(g)
        if ds == "Mindboggle101":
            for name, f in (("rederived", "brainmask.nii.gz"), ("tight", "brainmask_tight.nii.gz")):
                if os.path.exists(os.path.join(d, f)):
                    alts[(sp, ds, s)][name] = os.path.join(d, f)
        elif ds == "MRBrainS18":
            if os.path.exists(os.path.join(d, "segm.nii.gz")):
                alts[(sp, ds, s)]["segm"] = os.path.join(d, "segm.nii.gz")
            alts[(sp, ds, s)]["icv"] = g
        elif ds == "na216":
            base = C.DATA / "marmoset" / "na216" / "masks_qcpending" / s
            for name in ("noshell", "withshell", "atlasunion"):
                p = base / f"{s}_desc-{name}_mask.nii.gz"
                if p.exists():
                    alts[(sp, ds, s)][name] = str(p)
        elif ds == "czeibert2019_labelmap":
            p = C.DATA / "dog" / "czeibert2019_labelmap" / "masks" / "ind_ca_label_union.nii.gz"
            if p.exists():
                alts[(sp, ds, s)].update(label_union=str(p), envelope=g)
    return {k: v for k, v in alts.items() if len(v) >= 2 or "segm" in v}


def gt_variants(ds, alt):
    """Materialise the alternative GT arrays for one subject -> {name: bool array}, and the voxel ml."""
    if ds == "MRBrainS18":
        import nibabel as nib
        im = nib.load(alt["segm"])
        lab = np.asanyarray(im.dataobj).astype(int)
        v = {"icv_union": lab > 0, "brain_only_no_extracerebral_csf": (lab > 0) & (lab != 5)}
        icv, _ = load_bin(alt["icv"])
        if icv.shape == lab.shape:
            v["icv_released_derived"] = icv
        return v, float(np.prod(im.header.get_zooms()[:3])) / 1000
    v, vox = {}, None
    for name, p in alt.items():
        m, im = load_bin(p)
        v[name] = m
        vox = float(np.prod(im.header.get_zooms()[:3])) / 1000
    return v, vox


PAIRS = {"Mindboggle101": [("tight", "rederived")],
         "MRBrainS18": [("brain_only_no_extracerebral_csf", "icv_union"), ("icv_union", "icv_released_derived")],
         "na216": [("noshell", "withshell"), ("withshell", "atlasunion"), ("noshell", "atlasunion")],
         "czeibert2019_labelmap": [("label_union", "envelope")]}


def icv_proxy(alts):
    rows = []
    for (sp, ds, s), alt in sorted(alts.items()):
        try:
            v, vox = gt_variants(ds, alt)
        except Exception as e:
            rows.append(dict(species=sp, dataset=ds, subject=s, status=f"error: {e}"[:120]))
            continue
        for a, b in PAIRS.get(ds, []):
            if a in v and b in v and v[a].shape == v[b].shape:
                A, B = v[a], v[b]
                rows.append(dict(species=sp, dataset=ds, subject=s, status="ok", convention_a=a, convention_b=b,
                                 ml_a=A.sum() * vox, ml_b=B.sum() * vox, ratio_a_over_b=A.sum() / max(B.sum(), 1),
                                 dice_ab=dice(A, B), frac_a_inside_b=(A & B).sum() / max(A.sum(), 1),
                                 shell_ml=(B & ~A).sum() * vox))
    return rows


def pred_ratio(cells, priors):
    g = defaultdict(list)
    for c in cells:
        if c["status"] != "ok":
            continue
        fam = priors.get(c["method"], {}).get("family", "unknown")
        g[(c["source"], c["species"], c["dataset"], fam, c["role"], c["method"], c["domain"])].append(
            C.fnum(c["pred_gt_ratio"]))
    rows = []
    for (src, sp, ds, fam, role, m, dom), v in sorted(g.items()):
        v = np.array([x for x in v if np.isfinite(x)])
        if not len(v):
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        rows.append(dict(source=src, species=sp, dataset=ds, convention=C.CONVENTION.get(ds, "brain"), family=fam,
                         role=role, method=m, domain=dom, n=len(v), ratio_median=med, ratio_q1=q1, ratio_q3=q3,
                         share_over_1p05=(v > 1.05).mean(), share_under_0p95=(v < 0.95).mean()))
    return rows


def rescore(alts, masks_root, cells):
    rows = []
    seen = set()
    for (sp, ds, s), alt in sorted(alts.items()):
        mfiles = sorted(glob.glob(str(masks_root / sp / ds / "*" / f"{s}.nii.gz")))
        if not mfiles:
            continue
        v, vox = gt_variants(ds, alt)
        for mp in mfiles:
            m = C.norm_method(Path(mp).parent.name)
            P, _ = load_bin(mp)
            row = dict(method=m, species=sp, dataset=ds, subject=s, source="mask", pred_ml=P.sum() * vox)
            for name, G in v.items():
                if G.shape == P.shape:
                    row[f"dice_vs_{name}"] = dice(P, G)
                    row[f"ratio_vs_{name}"] = P.sum() / max(G.sum(), 1)
            rows.append(row)
            seen.add((m, sp, ds, s))
    # Mindboggle bounds where no mask was saved (v1 and grg1 cells): T subset of R assumed, slack counted
    mb_counts = {}
    for c in cells:
        if c["dataset"] != "Mindboggle101" or c["status"] != "ok":
            continue
        k = (c["method"], c["species"], c["dataset"], c["subject"])
        if k in seen or (c["species"], c["dataset"], c["subject"]) not in alts:
            continue
        alt = alts[(c["species"], c["dataset"], c["subject"])]
        if "tight" not in alt or "rederived" not in alt:
            continue
        key = (c["species"], c["dataset"], c["subject"])
        if key not in mb_counts:
            T, _ = load_bin(alt["tight"])
            R, _ = load_bin(alt["rederived"])
            mb_counts[key] = (int((R & T).sum()), int(R.sum()), int(T.sum()))
        RnT, nR, nT = mb_counts[key]
        dR, P, G = c["dice"], C.fnum(c["pred_voxels"]), C.fnum(c["gt_voxels"])
        if not np.isfinite(G) or abs(G - nR) > 0.001 * nR:
            continue
        IR = dR * (P + nR) / 2
        lo = max(0.0, IR - (nR - RnT)); hi = min(IR + (nT - RnT), nT, P)
        rows.append(dict(method=c["method"], species=c["species"], dataset=c["dataset"], subject=c["subject"],
                         source=f"bounds_{c['source']}", dice_vs_rederived=dR,
                         dice_vs_tight_lo=2 * lo / (P + nT), dice_vs_tight_hi=2 * hi / (P + nT),
                         ratio_vs_rederived=P / nR, ratio_vs_tight=P / nT))
    return rows


def figures(out, vol_rows, ratio_rows, icv_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = out / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    if vol_rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        ds = sorted({(r["species"], r["dataset"]) for r in vol_rows})
        data = [[r["gt_ml"] for r in vol_rows if (r["species"], r["dataset"]) == k] for k in ds]
        ax.boxplot(data)
        ax.set_yscale("log"); ax.set_ylabel("GT brain volume (ml, log)")
        ax.set_xticks(range(1, len(ds) + 1), [f"{a}\n{b}" for a, b in ds], rotation=90, fontsize=6)
        ax.set_title("Box 1 stub: GT volume per dataset")
        fig.tight_layout(); [fig.savefig(fd / f"box1_gt_volume.{e}") for e in ("png", "pdf")]; plt.close(fig)
    if ratio_rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        fams = sorted({r["family"] for r in ratio_rows})
        data = [[r["ratio_median"] for r in ratio_rows if r["family"] == f] for f in fams]
        ax.boxplot(data); ax.axhline(1, color="k", lw=0.5)
        ax.set_xticks(range(1, len(fams) + 1), fams); ax.set_ylabel("median pred/GT volume (per method x dataset)")
        ax.set_title("Box 1 stub: method convention by family")
        fig.tight_layout(); [fig.savefig(fd / f"box1_pred_gt_ratio.{e}") for e in ("png", "pdf")]; plt.close(fig)
    ok = [r for r in icv_rows if r.get("status") == "ok"]
    if ok:
        fig, ax = plt.subplots(figsize=(7, 4))
        keys = sorted({(r["dataset"], r["convention_a"], r["convention_b"]) for r in ok})
        data = [[r["ratio_a_over_b"] for r in ok if (r["dataset"], r["convention_a"], r["convention_b"]) == k]
                for k in keys]
        ax.boxplot(data); ax.axhline(1, color="k", lw=0.5)
        ax.set_xticks(range(1, len(keys) + 1), [f"{d}\n{a}/{b}" for d, a, b in keys], fontsize=6, rotation=30)
        ax.set_ylabel("volume ratio"); ax.set_title("Box 1 stub: convention shift")
        fig.tight_layout(); [fig.savefig(fd / f"box1_convention_shift.{e}") for e in ("png", "pdf")]; plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--masks", default=str(C.MASKS))
    ap.add_argument("--cells", default="", help="cells_v2.csv (default <out>/cells_v2.csv)")
    ap.add_argument("--max-per-dataset", type=int, default=0, help="cap GT masks read per dataset (0 = all)")
    ap.add_argument("--datasets", default="", help="restrict to these datasets (comma list)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    man = C.load_manifests()
    if a.datasets:
        keep = set(a.datasets.split(","))
        man = {k: v for k, v in man.items() if k[1] in keep}
    vol, vol_subj = gt_volumes(man, out, a.max_per_dataset)
    C.write_csv(out / "conventions_gt_volume.csv", vol)
    alts = alt_gts(man)
    icv = icv_proxy(alts)
    C.write_csv(out / "conventions_icv_proxy.csv", icv)
    cp = Path(a.cells) if a.cells else out / "cells_v2.csv"
    cells = []
    if cp.exists():
        cells = C.read_csv(cp)
        for c in cells:
            c["dice"] = C.fnum(c["dice"])
    else:
        print(f"[info] {cp} absent: run aggregate_v2.py first for pred/GT ratios")
    ratio = pred_ratio(cells, C.load_priors())
    C.write_csv(out / "conventions_pred_gt_ratio.csv", ratio)
    rs = rescore(alts, Path(a.masks).expanduser(), cells)
    C.write_csv(out / "conventions_rescore.csv", rs)
    if not a.no_figures:
        figures(out, vol_subj, ratio, icv)
    print(f"convention datasets with alternatives: {sorted({k[1] for k in alts})}; subjects {len(alts)}")


if __name__ == "__main__":
    main()
