"""Cross-species transfer matrix (EXECUTION_PLAN 5.4, Fig 5): in-domain vs out-of-domain performance per method
family x target species, with brain-volume and contrast covariates.

Inputs
  <out>/cells_v2.csv (aggregate_v2.py; grg1 standard-orientation cells), method_priors_coded.csv (family),
  review/extraction.csv via common.load_priors (contrast prior text), registry (role, claimed species)
Outputs (--out)
  transfer_method_species.csv  per (method, target species): domain, family, role, n cells, failure rate,
                               dataset-balanced median ITT Dice and success-only Dice, median nHD95, target median
                               GT volume (ml), log10 volume ratio to the nearest claimed species, dataset contrast(s),
                               method contrast prior, contrast_match
  transfer.csv                 per (family, target species, domain): n methods, median over methods of the
                               method-level ITT Dice, IQR, failure rate; the in-domain vs out-of-domain gap per
                               family x species (Fig 5 matrix)
  transfer_covariates.csv      Spearman (out-of-domain cells, method-level) of ITT Dice vs |log volume ratio|,
                               and Mann-Whitney contrast_match yes vs no (exploratory; not pre-specified)
  figures/fig5_transfer_matrix.{png,pdf}  heatmap stub (family x species, ITT Dice; in-domain cells outlined)
Guarded cells (circularity proven/suspected) are excluded; survey-tier GT and stress modalities excluded.

Usage: python transfer_matrix.py [--out DIR]
"""
from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

import common as C

V_REF = {"human": 1200, "macaque": 90, "marmoset": 8, "rat": 2.3, "mouse": 0.45, "pig": 100, "rabbit": 10, "dog": 80}


def method_contrast(text: str) -> str:
    t = (text or "").lower()
    if not t or "unverified: not" in t:
        return "unknown"
    if re.match(r"^(unverified: )?no\b", t):
        return "any"
    t1, t2 = "t1" in t, "t2" in t
    return "T1+T2" if t1 and t2 else "T1" if t1 else "T2" if t2 else "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    cp = out / "cells_v2.csv"
    if not cp.exists():
        print(f"{cp} absent: run aggregate_v2.py first")
        return
    pri = C.load_priors()
    ext = {r["catalog_id"]: r for r in C.read_csv(C.EXTRACTION)} if C.EXTRACTION.exists() else {}
    contrast = {m: method_contrast(ext.get(p["catalog_id"], {}).get("prior_contrast_modality", "")) for m, p in pri.items()}
    cells = [c for c in C.read_csv(cp) if c["source"] == "grg1" and c["tier_group"] != "survey"
             and c["modality"] not in C.STRESS_MODALITIES and c["circ_guard"] in ("0", 0)
             and c["status"] not in ("skipped_by_design", "pending", "infra_missing")]
    vol = defaultdict(dict)
    for c in cells:
        v = C.fnum(c["gt_ml"])
        if math.isfinite(v):
            vol[c["species"]][(c["dataset"], c["subject"])] = v
    vmed = {sp: float(np.median(list(d.values()))) for sp, d in vol.items()}
    g = defaultdict(lambda: defaultdict(list))
    for c in cells:
        g[(c["method"], c["species"])][c["dataset"]].append(c)
    mrows = []
    for (m, sp), dsets in sorted(g.items()):
        allc = [c for v in dsets.values() for c in v]
        ok = [c for c in allc if c["status"] == "ok"]
        claimed = C.claimed_of(m)
        lv = min((abs(math.log10(vmed[sp] / V_REF[c])) for c in claimed if c in V_REF and sp in vmed),
                 default=np.nan)
        mods = sorted({c["modality"] for c in allc})
        mc = contrast.get(m, "unknown")
        match = ("na" if mc in ("unknown",) else "yes" if mc == "any" or any(x[:2] in mc for x in mods)
                 else "no")
        mrows.append(dict(method=m, target_species=sp, domain=allc[0]["domain"],
                          family=pri.get(m, {}).get("family", "unknown"), role=allc[0]["role"],
                          claimed=";".join(claimed), n_cells=len(allc), n_ok=len(ok),
                          failure_rate=1 - len(ok) / len(allc),
                          itt_dice_balanced_median=float(np.median([np.median([C.fnum(c["itt_dice"]) for c in v])
                                                                    for v in dsets.values()])),
                          dice_ok_median=float(np.median([C.fnum(c["dice"]) for c in ok])) if ok else np.nan,
                          nhd95_ok_median=float(np.median([C.fnum(c["nhd95"]) for c in ok])) if ok else np.nan,
                          target_gt_ml=vmed.get(sp, np.nan), abs_log10_vol_ratio_nearest_claimed=lv,
                          dataset_modalities=";".join(mods), method_contrast_prior=mc, contrast_match=match,
                          datasets=";".join(sorted(dsets))))
    C.write_csv(out / "transfer_method_species.csv", mrows)
    fam = defaultdict(list)
    for r in mrows:
        fam[(r["family"], r["target_species"], r["domain"])].append(r)
    trows = []
    for (f, sp, dom), rs in sorted(fam.items()):
        v = np.array([r["itt_dice_balanced_median"] for r in rs])
        trows.append(dict(family=f, target_species=sp, domain=dom, n_methods=len(rs),
                          methods=";".join(r["method"] for r in rs), itt_dice_median=np.median(v),
                          itt_dice_q1=np.percentile(v, 25), itt_dice_q3=np.percentile(v, 75),
                          failure_rate_median=np.median([r["failure_rate"] for r in rs]),
                          target_gt_ml=rs[0]["target_gt_ml"]))
    idx = {(r["family"], r["target_species"], r["domain"]): r for r in trows}
    for r in trows:
        o = idx.get((r["family"], r["target_species"], "in_domain"))
        if r["domain"] == "out_of_domain" and o:
            r["gap_vs_in_domain_same_species"] = o["itt_dice_median"] - r["itt_dice_median"]
    C.write_csv(out / "transfer.csv", trows)
    crows = []
    ood = [r for r in mrows if r["domain"] == "out_of_domain" and math.isfinite(r["abs_log10_vol_ratio_nearest_claimed"])]
    if len(ood) >= 5:
        rho, p = spearmanr([r["abs_log10_vol_ratio_nearest_claimed"] for r in ood],
                           [r["itt_dice_balanced_median"] for r in ood])
        crows.append(dict(analysis="ood_itt_dice_vs_abs_log_volume_ratio", n=len(ood), stat=rho, p=p,
                          note="exploratory; pairs share methods (see assumption_failure b2 for the permutation test)"))
    y = [r["itt_dice_balanced_median"] for r in mrows if r["domain"] == "out_of_domain" and r["contrast_match"] == "yes"]
    n = [r["itt_dice_balanced_median"] for r in mrows if r["domain"] == "out_of_domain" and r["contrast_match"] == "no"]
    if len(y) >= 3 and len(n) >= 3:
        u = mannwhitneyu(y, n, alternative="two-sided")
        crows.append(dict(analysis="ood_itt_dice_contrast_match_yes_vs_no", n=len(y) + len(n), stat=u.statistic,
                          p=u.pvalue, effect_cliffs=C.cliffs(y, n), note=f"n_yes={len(y)} n_no={len(n)}; exploratory"))
    C.write_csv(out / "transfer_covariates.csv", crows, ["analysis", "n", "stat", "p", "effect_cliffs", "note"])
    if not a.no_figures and trows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fams = sorted({r["family"] for r in trows})
        sps = [s for s in ("human", "macaque", "marmoset", "dog", "pig", "rabbit", "rat", "mouse")
               if any(r["target_species"] == s for r in trows)]
        M = np.full((len(fams), len(sps)), np.nan)
        ind = np.zeros_like(M, bool)
        for r in trows:
            i, j = fams.index(r["family"]), sps.index(r["target_species"])
            if r["domain"] == "in_domain":
                ind[i, j] = True
            # show out-of-domain value; in-domain overrides only where no out-of-domain methods exist
            if r["domain"] == "out_of_domain" or not math.isfinite(M[i, j]):
                M[i, j] = r["itt_dice_median"]
        fig, ax = plt.subplots(figsize=(1 + 0.8 * len(sps), 1 + 0.5 * len(fams)))
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        for i in range(len(fams)):
            for j in range(len(sps)):
                if math.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
                if ind[i, j]:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="r", lw=1.5))
        ax.set_xticks(range(len(sps)), sps, rotation=45); ax.set_yticks(range(len(fams)), fams)
        fig.colorbar(im, ax=ax, label="median ITT Dice (out-of-domain methods)")
        ax.set_title("Fig 5 stub: transfer matrix (red = family has in-domain methods)", fontsize=8)
        fd = out / "figures"; fd.mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); [fig.savefig(fd / f"fig5_transfer_matrix.{e}") for e in ("png", "pdf")]; plt.close(fig)


if __name__ == "__main__":
    main()
