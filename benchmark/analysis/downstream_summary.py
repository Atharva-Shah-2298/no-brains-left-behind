"""Downstream consequence of the brain mask (PROTOCOL §9; analysis as specified in DOWNSTREAM_PLAN.md).

Inputs
  ~/bex_results/downstream_quartz/<round>/<dataset>__<subject>/downstream.csv   (Slurm score units, loo atlas;
                                       --root, --round; collect.sh pulls them from Slate)
  <out>/cells_v2.csv                   (aggregate_v2.py: standard-orientation Dice and nHD95 of each mask)
  ~/bex_results/masks/human/<dataset>/<method>/<subject>.nii.gz   (masks that should have been scored)
Outputs (--out, default benchmark/analysis/out/)
  downstream_cells_v2.csv    per (dataset, subject, method): mean label Dice, delta vs the GT-mask run, MNI
                             consistency vs gt, brain-volume error, the mask's Dice / nHD95, domain, circularity guard
  downstream_summary_v2.csv  per (dataset, method, domain): n masks, n scored, median delta + IQR, mean delta +
                             bootstrap 95% CI, paired Wilcoxon (method vs gt label Dice) with Holm across methods,
                             median consistency and volume error, Spearman of delta vs the mask's Dice and nHD95
  downstream_spearman_v2.csv pooled over all scored (method, subject) pairs per dataset (and per domain):
                             does the extraction score predict the downstream harm?
A mask that exists but has no downstream row (registration failed) is counted in n_unscored, never imputed.

Usage: python downstream_summary.py [--round r1] [--out DIR] [--nboot 2000]
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

import common as C

ROOT = C.HOME / "bex_results" / "downstream_quartz"


def spear(x, y) -> tuple:
    p = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    if len(p) < 5:
        return np.nan, np.nan, len(p)
    r = spearmanr([a for a, _ in p], [b for _, b in p])
    return float(r.statistic), float(r.pvalue), len(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--round", default="r1")
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    rows = []
    for f in sorted((Path(a.root) / a.round).glob("*/downstream.csv")):
        with f.open(newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r["atlas_mode"] == "loo" and r["source"] != "gt"]
    ext = {(r["method"], r["dataset"], r["subject"]): r for r in C.read_csv(out / "cells_v2.csv")
           if r["species"] == "human"}
    circ = C.load_circularity()
    cells = []
    for r in rows:
        m = C.norm_method(r["source"])
        e = ext.get((m, r["dataset"], r["subject"]), {})
        dom, _ = C.domain_of(m, "human")
        cst, _, _ = C.circ_lookup(circ, m, "human", r["dataset"])
        cells.append(dict(dataset=r["dataset"], subject=r["subject"], method=m, domain=dom,
                          circ_status=cst, circ_guard=int(cst in ("proven", "suspected")),
                          n_labels=r["n_labels"], label_dice_mean=C.fnum(r["label_dice_mean"]),
                          delta_label_dice_vs_gt=C.fnum(r["delta_label_dice_vs_gt"]),
                          consistency_dice_mni_vs_gt=C.fnum(r["consistency_dice_mni_vs_gt"]),
                          vol_err_pct=C.fnum(r["vol_err_pct"]), mask_status=e.get("status", ""),
                          mask_dice=C.fnum(e.get("dice")), mask_nhd95=C.fnum(e.get("nhd95"))))
    C.write_csv(out / "downstream_cells_v2.csv", cells)

    scored = defaultdict(list)
    for c in cells:
        scored[(c["dataset"], c["method"])].append(c)
    # standard-orientation masks only: <subject>.nii.gz (v1 battery runs also left <subject>__<orientation> files)
    n_masks = defaultdict(int)
    for ds in {c["dataset"] for c in cells}:
        for p in (C.MASKS / "human" / ds).glob("*"):
            n_masks[(ds, C.norm_method(p.name))] += sum("__" not in f.name for f in p.glob("*.nii.gz"))
    srows = []
    for ds, m in sorted(set(scored) | {k for k, n in n_masks.items() if n}):
        cs = scored.get((ds, m), [])
        d = [c["delta_label_dice_vs_gt"] for c in cs]
        st = C.describe(d, a.nboot)
        dd = np.asarray([x for x in d if math.isfinite(x)])
        p = float(wilcoxon(dd).pvalue) if len(dd) >= 5 and not np.allclose(dd, 0) else np.nan
        rho_d, p_d, _ = spear([c["mask_dice"] for c in cs], d)
        rho_h, p_h, _ = spear([c["mask_nhd95"] for c in cs], d)
        dom, _ = C.domain_of(m, "human")
        cst, _, _ = C.circ_lookup(circ, m, "human", ds)
        srows.append(dict(dataset=ds, method=m, domain=dom, circ_guard=int(cst in ("proven", "suspected")),
                          n_masks=n_masks[(ds, m)], n_scored=len(cs), n_unscored=max(n_masks[(ds, m)] - len(cs), 0),
                          **{f"delta_{k}": v for k, v in st.items()}, wilcoxon_p=p, wilcoxon_p_holm=np.nan,
                          consistency_median=np.nanmedian([c["consistency_dice_mni_vs_gt"] for c in cs]) if cs else np.nan,
                          vol_err_pct_median=np.nanmedian([c["vol_err_pct"] for c in cs]) if cs else np.nan,
                          spearman_delta_vs_dice=rho_d, spearman_delta_vs_dice_p=p_d,
                          spearman_delta_vs_nhd95=rho_h, spearman_delta_vs_nhd95_p=p_h))
    for ds in {r["dataset"] for r in srows}:
        sub = [r for r in srows if r["dataset"] == ds and math.isfinite(r["wilcoxon_p"])]
        for r, q in zip(sub, C.holm([r["wilcoxon_p"] for r in sub])):
            r["wilcoxon_p_holm"] = q
    C.write_csv(out / "downstream_summary_v2.csv", srows)

    prow = []
    for ds in sorted({c["dataset"] for c in cells}):
        for dom in ("all", "in_domain", "out_of_domain"):
            cs = [c for c in cells if c["dataset"] == ds and (dom == "all" or c["domain"] == dom)
                  and not c["circ_guard"]]
            for metric in ("mask_dice", "mask_nhd95", "vol_err_pct"):
                rho, p, n = spear([c[metric] for c in cs], [c["delta_label_dice_vs_gt"] for c in cs])
                prow.append(dict(dataset=ds, domain=dom, predictor=metric, outcome="delta_label_dice_vs_gt",
                                 n_pairs=n, n_methods=len({c["method"] for c in cs}), spearman_rho=rho,
                                 spearman_p=p))
    C.write_csv(out / "downstream_spearman_v2.csv", prow)


if __name__ == "__main__":
    main()
