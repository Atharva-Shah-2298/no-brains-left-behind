"""Main figures 1-6.

Reads benchmark/analysis/out/*.csv (run 2026-12-14), benchmark/audit/CIRCULARITY_PREMIUM.md and the method
registry; writes paper/figures/fig{1..6}.{pdf,png}. Widths follow Nature Methods (183 mm double column).
Numbers the text quotes are printed to stdout so they can be checked against the figure.
Usage (grg1): ~/miniconda3/envs/bex-harness/bin/python paper/make_figures.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "benchmark" / "analysis" / "out"
FIG = REPO / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "benchmark" / "analysis"))
import common as C  # noqa: E402

MM = 1 / 25.4
W2 = 183 * MM
plt.rcParams.update({
    "font.family": "Arimo", "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5, "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "legend.frameon": False,
})
SPECIES = ["human", "macaque", "marmoset", "dog", "pig", "rabbit", "rat", "mouse"]
SPC = {"human": "#000000", "macaque": "#E69F00", "marmoset": "#D55E00", "dog": "#CC79A7", "pig": "#F0A3C0",
       "rabbit": "#56B4E9", "rat": "#0072B2", "mouse": "#009E73"}
ROLE = {"human_baseline": "Human tool", "generalist": "Multi-species tool", "specialist": "Single-species tool"}
ROLEC = {"human_baseline": "#7F7F7F", "generalist": "#882255", "specialist": "#117733"}
FAMILY = {"CM": "Classical", "DL": "Deep learning", "FM": "Foundation model", "HY": "Hybrid",
          "SYN": "Synthetic-trained", "TA": "Template / atlas"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG / name}.pdf/.png")


def label(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


cells = pd.read_csv(OUT / "cells_v2.csv", low_memory=False)
g = cells[(cells.source == "grg1") & cells.raw_path.notna() & (cells.tier_group != "survey")]
claims = pd.read_csv(OUT / "claims_v2.csv")
# headline set = explicit claims (validated / stated / species preset); generic "any species" claims are reported apart
verdict = claims[(claims.verdict_row == 1) & (claims.claim_level != "generic")].copy()
AUDIT = pd.read_csv(REPO / "benchmark" / "audit" / "claims_audit.csv")
CLAIM_LEVEL = {(m, s): lv for m, s, lv in zip(AUDIT.method, AUDIT.species, AUDIT.claim_level)}


# ---------------------------------------------------------------- Fig 1: design
def fig1():
    fig = plt.figure(figsize=(W2, 78 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 2.3], wspace=0.55)
    subj = g.drop_duplicates(["species", "dataset", "subject"])
    vol = pd.read_csv(OUT / "conventions_gt_volume.csv")
    vol = vol[vol.gt_tier.isin(["gold", "silver"])]
    order = sorted(SPECIES, key=lambda s: -vol[vol.species == s].gt_ml_median.median())
    # a: scored scans per species by tier
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(order))
    for tier, col in (("gold", "#444444"), ("silver", "#BBBBBB")):
        n = [((subj.species == s) & (subj.tier_group == tier)).sum() for s in order]
        left = [((subj.species == s) & (subj.tier_group == "gold")).sum() if tier == "silver" else 0 for s in order]
        ax.barh(y, n, left=left, color=col, height=0.7, label=tier.capitalize())
    for i, s in enumerate(order):
        nd = subj[subj.species == s].dataset.nunique()
        ax.text((subj.species == s).sum() * 1.15, i, f"{nd} ds", va="center", fontsize=5)
    ax.set_xscale("log")
    ax.set_xlim(5, 6000)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("Scored scans")
    ax.legend(loc="lower right", handlelength=1)
    label(ax, "a", x=-0.45)
    print("fig1a scans", {s: int((subj.species == s).sum()) for s in order}, "total", len(subj),
          "datasets", subj[["species", "dataset"]].drop_duplicates().shape[0])
    # b: brain volume
    ax = fig.add_subplot(gs[1], sharey=None)
    for i, s in enumerate(order):
        v = vol[vol.species == s]
        ax.scatter(v.gt_ml_median, [i] * len(v), s=8, color=SPC[s], zorder=3)
        ax.plot([v.gt_ml_min.min(), v.gt_ml_max.max()], [i, i], color=SPC[s], lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y, [""] * len(order))
    ax.invert_yaxis()
    ax.set_xlabel("Brain volume of the ground truth (ml)")
    label(ax, "b", x=-0.12)
    # c: method x species matrix
    ax = fig.add_subplot(gs[2])
    methods = sorted(g.method.unique(), key=lambda m: (list(ROLE).index(C.role_of(m)) if C.role_of(m) in ROLE else 9, m))
    tested = set(zip(g.method, g.species))
    M = np.zeros((len(methods), len(SPECIES)))
    for i, m in enumerate(methods):
        for j, s in enumerate(SPECIES):
            dom, _ = C.domain_of(m, s)
            lv = CLAIM_LEVEL.get((m, s), "none")
            M[i, j] = (0 if (m, s) not in tested else 4 if lv in ("validated", "stated", "species_mode")
                       else 3 if lv == "generic" else 2)
            if dom == "skipped_by_design":
                M[i, j] = 1
    cmap = matplotlib.colors.ListedColormap(["#FFFFFF", "#EEEEEE", "#DEEBF7", "#9ECAE1", "#08519C"])
    ax.imshow(M.T, cmap=cmap, vmin=0, vmax=4, aspect="auto")
    ax.set_yticks(range(len(SPECIES)), SPECIES)
    ax.set_xticks(range(len(methods)), methods, rotation=90, fontsize=5)
    for i, m in enumerate(methods):
        ax.get_xticklabels()[i].set_color(ROLEC.get(C.role_of(m), "k"))
    ax.set_xticks(np.arange(-.5, len(methods)), minor=True)
    ax.set_yticks(np.arange(-.5, len(SPECIES)), minor=True)
    ax.grid(which="minor", color="white", lw=0.4)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(handles=[Patch(color="#08519C", label="Claimed explicitly by its authors (quoted source)"),
                       Patch(color="#9ECAE1", label="Covered only by a generic claim (\"any species\")"),
                       Patch(color="#DEEBF7", label="Not claimed, tested"),
                       Patch(color="#EEEEEE", label="Skipped by design")] +
              [Patch(color=c, label=ROLE[r]) for r, c in ROLEC.items()],
              loc="upper left", bbox_to_anchor=(0, -0.36), ncol=3, handlelength=1, fontsize=5)
    label(ax, "c", x=-0.08, y=1.04)
    print("fig1c methods", len(methods), "explicit claims tested", int((M == 4).sum()), "generic", int((M == 3).sum()),
          "tested pairs", int((M >= 2).sum()))
    save(fig, "fig1")


# ---------------------------------------------------------------- Fig 2: claimed vs delivered
def fig2():
    v = verdict.copy()
    v["sp_i"] = v.species.map({s: i for i, s in enumerate(SPECIES)})
    v = v.sort_values(["sp_i", "itt_dice_mean"], ascending=[True, False]).reset_index(drop=True)
    fig = plt.figure(figsize=(W2, 150 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 0.55, 1.2], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    axf = fig.add_subplot(gs[1], sharey=ax)
    y = np.arange(len(v))
    ax.axvspan(0, 0.9, color="#F2F2F2", zorder=0)
    ax.axvline(0.9, color="#999999", lw=0.5, ls="--")
    ax.axvline(0.95, color="#999999", lw=0.5, ls=":")
    marker = lambda lv: "o" if lv in ("validated", "registry") else "s"  # noqa: E731
    for i, r in v.iterrows():
        c = ROLEC.get(r.role, "k")
        ax.scatter(r.itt_dice_mean, i, s=9, marker=marker(r.claim_level), color=c if not r.guarded else "white",
                   edgecolor=c, lw=0.6, zorder=3)
        axf.barh(i, r.failure_rate, color="#C0392B", height=0.7)
    ax.set_yticks(y, [f"{m}" for m in v.method], fontsize=4.8)
    ax.set_ylim(len(v) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Dice, failures counted as 0 (mean)")
    # species brackets
    for s in SPECIES:
        idx = v.index[v.species == s]
        if len(idx) == 0:
            continue
        ax.axhline(idx.max() + 0.5, color="#BBBBBB", lw=0.4)
        ax.text(0.01, idx.min() - 0.1, s, fontsize=5.5, fontweight="bold", va="top", color=SPC[s])
    axf.set_xlim(0, 1)
    axf.set_xlabel("Failure rate")
    axf.tick_params(labelleft=False)
    for i in range(len(v) - 1):
        if v.species[i] != v.species[i + 1]:
            axf.axhline(i + 0.5, color="#BBBBBB", lw=0.4)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, markersize=3, label=ROLE[r]) for r, c in ROLEC.items()]
              + [Line2D([], [], marker="o", ls="", mfc="white", mec="k", markersize=3,
                        label="Circularity-guarded: trained on the test data, or GT built the same way"),
                 Line2D([], [], marker="o", ls="", color="k", markersize=3, label="Claim validated in the method's paper"),
                 Line2D([], [], marker="s", ls="", color="k", markersize=3,
                        label="Claim stated, or species preset shipped, without validation")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1)
    label(ax, "a", x=-0.22, y=1.0)
    # b: share by species
    axb = fig.add_subplot(gs[2])
    rows = []
    for s in SPECIES:
        d = v[v.species == s]
        rows.append((s, (d.itt_dice_mean >= 0.95).sum(), ((d.itt_dice_mean >= 0.9) & (d.itt_dice_mean < 0.95)).sum(),
                     (d.itt_dice_mean < 0.9).sum()))
    yy = np.arange(len(rows))
    left = np.zeros(len(rows))
    for k, (lab, col) in enumerate((("≥ 0.95", "#1B7837"), ("0.90–0.95", "#ACD39E"), ("< 0.90", "#C0392B"))):
        n = np.array([r[k + 1] for r in rows])
        axb.barh(yy, n, left=left, color=col, height=0.6, label=lab)
        left += n
    for i, r in enumerate(rows):
        axb.text(sum(r[1:]) + 0.3, i, f"{r[3]}/{sum(r[1:])}" if sum(r[1:]) else "no explicit claim",
                 va="center", fontsize=5, color="k" if sum(r[1:]) else "#777777")
    axb.set_yticks(yy, [r[0] for r in rows])
    axb.invert_yaxis()
    axb.set_xlabel("Claimed method–species pairs")
    axb.legend(title="Dice (failures = 0)", loc="upper left", bbox_to_anchor=(0, -0.22), title_fontsize=5.5,
               handlelength=1, ncol=3, alignment="left")
    axb.set_position([axb.get_position().x0 + 0.06, 0.62, axb.get_position().width - 0.06, 0.27])
    label(axb, "b", x=-0.3)
    # c: threshold sensitivity
    th = pd.read_csv(OUT / "claims_threshold_v2.csv")
    axc = fig.add_axes([axb.get_position().x0, 0.13, axb.get_position().width, 0.30])
    for name, col, ls, lab, ycol, ncol in (
            ("claimed_unguarded", "#C0392B", "-", "All explicit claims", "share_below", "n_pairs"),
            ("validated_unguarded", "#C0392B", ":", "Claims validated in the paper", "share_below", "n_pairs"),
            ("generic_unguarded", "#777777", "--", "Generic claims (\"any species\")", "share_below", "n_pairs")):
        d = th[th.set == name]
        axc.plot(d.threshold, 100 * d[ycol], color=col, ls=ls, lw=1, label=f"{lab} (n = {int(d[ncol].iloc[0])})")
    axc.axvline(0.9, color="#999999", lw=0.5, ls="--")
    axc.set_xlim(0.5, 0.99)
    axc.set_ylim(0, 100)
    axc.set_xlabel("Dice threshold (failures = 0)")
    axc.set_ylabel("Claimed pairs that fail (%)")
    axc.legend(loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=4.8, handlelength=1.8)
    label(axc, "c", x=-0.3)
    for t in (0.7, 0.8, 0.85, 0.9, 0.95):
        r = th[(th.set == "claimed_unguarded") & (np.isclose(th.threshold, t))].iloc[0]
        print(f"fig2c t={t}: upright {r.share_below:.3f} of {r.n_pairs}")
    u = v[v.guarded == 0]
    print(f"fig2 unguarded {len(u)} below0.90 {(u.itt_dice_mean < 0.9).sum()} below0.95 {(u.itt_dice_mean < 0.95).sum()}; "
          f"all {len(v)} below0.90 {(v.itt_dice_mean < 0.9).sum()}")
    save(fig, "fig2")


# ---------------------------------------------------------------- Fig 3: rotation
def fig3():
    ceil = pd.read_csv(OUT / "so3_ceiling_v2.csv")
    v = verdict[(verdict.guarded == 0) & (verdict.battery_n > 0)].copy()
    fig = plt.figure(figsize=(W2, 64 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1.05], wspace=0.55)
    # a: interpolation ceiling of the oblique battery per dataset (perfect extractor's round-trip Dice)
    ax = fig.add_subplot(gs[0])
    sel = ceil[ceil.dataset.isin(sorted({d for ds in verdict.datasets for d in ds.split(";")}))]
    # human primary set is T1-weighted only: drop the non-T1 SynthStrip battery subjects
    mod = g.drop_duplicates(["species", "dataset", "subject"]).set_index(["species", "dataset", "subject"]).modality
    sel = sel[[not (sp == "human" and mod.get((sp, ds, s), "") != "T1w")
               for sp, ds, s in zip(sel.species, sel.dataset, sel.subject)]]
    order = sel.groupby(["species", "dataset"]).ceiling_dice.median().sort_values().index.tolist()
    for i, (sp, ds) in enumerate(order):
        d = sel[(sel.species == sp) & (sel.dataset == ds)].ceiling_dice
        ax.scatter(d, np.full(len(d), i) + np.random.default_rng(1).uniform(-0.2, 0.2, len(d)), s=3, color=SPC[sp],
                   alpha=0.6, lw=0)
    ax.axvline(0.9, color="#C0392B", lw=0.6, ls="--")
    ax.set_yticks(range(len(order)), [f"{sp}: {ds.replace('_', ' ')}" for sp, ds in order], fontsize=4.6)
    ax.set_xlim(0, 1.01)
    ax.set_xlabel("Ground truth rotated and back (Dice)\n= best possible score, oblique rotations")
    label(ax, "a", x=-0.9)
    print("fig3a datasets", order)
    # b: claims that work upright (ITT Dice >= 0.80): lossless reorientation (subjects whose upright mask is usable)
    #    vs interpolation-valid oblique rotation
    ax = fig.add_subplot(gs[1])
    u = v[v.itt_dice_mean >= 0.80]
    for s in SPECIES:
        d = u[u.species == s]
        ax.scatter(d.battery_axis_success_if_upright_ok, d.battery_so3_success.fillna(-0.08), s=9, color=SPC[s],
                   alpha=0.85, lw=0, label=s if len(d) else None)
    for _, r in u.iterrows():
        y = r.battery_so3_success
        if (np.isfinite(y) and y < 0.5) or r.battery_axis_success_if_upright_ok < 0.9:
            ax.annotate(f"{r.method} ({r.species})", (r.battery_axis_success_if_upright_ok, y), fontsize=4.3,
                        xytext=(3, 0), textcoords="offset points", va="center",
                        ha="left" if r.battery_axis_success_if_upright_ok < 0.6 else "right")
    nan_n = int(u.battery_so3_success.isna().sum())
    ax.axhline(-0.04, color="#BBBBBB", lw=0.4)
    ax.text(0.02, -0.075, f"no valid oblique orientation (n = {nan_n})", fontsize=4.5, color="#777777", va="center")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.11, 1.03)
    ax.set_xlabel("90°/180° reorientations with a usable mask\n(lossless; subjects usable upright)")
    ax.set_ylabel("Oblique rotations with a usable mask\n(interpolated; valid orientations only)")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=0.8, columnspacing=0.6, fontsize=5)
    label(ax, "b", x=-0.32)
    print(f"fig3b upright-working claims {len(u)}; axis<0.9 {int((u.battery_axis_success_if_upright_ok < 0.9).sum())}; "
          f"valid oblique {int(u.battery_so3_success.notna().sum())}, <0.5 {int((u.battery_so3_success < 0.5).sum())}, "
          f"<0.9 {int((u.battery_so3_success < 0.9).sum())}")
    # c: claims (with a valid oblique test) that hold, by Dice required upright x share of orientations required
    ax = fig.add_subplot(gs[2])
    w = v[v.battery_so3_success.notna()]
    dice_t = [0.80, 0.85, 0.90, 0.95]
    rot_t = [0.5, 0.6, 0.7, 0.8, 0.9]
    ok_rot = lambda rq: (w.battery_axis_success >= rq) & (w.battery_so3_success >= rq)  # noqa: E731
    G = np.array([[((w.itt_dice_mean >= d) & ok_rot(rq)).sum() for d in dice_t] for rq in rot_t])
    G0 = np.array([(w.itt_dice_mean >= d).sum() for d in dice_t])
    im = ax.imshow(100 * G / len(w), cmap="Blues", vmin=0, vmax=100, origin="lower", aspect="auto")
    for i in range(len(rot_t)):
        for j in range(len(dice_t)):
            ax.text(j, i, f"{G[i, j]}", ha="center", va="center", fontsize=5.5,
                    color="white" if G[i, j] / len(w) > 0.5 else "k")
    ax.set_xticks(range(len(dice_t)), [f"{d:.2f}\n({g})" for d, g in zip(dice_t, G0)], fontsize=5)
    ax.set_yticks(range(len(rot_t)), [f"{int(100 * r)}%" for r in rot_t])
    ax.set_xlabel("Dice required upright (failures = 0)")
    ax.set_ylabel("Share of reorientations and of\nvalid oblique rotations required")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(f"Claims that hold (% of {len(w)})", fontsize=5)
    cb.ax.tick_params(labelsize=5)
    label(ax, "c", x=-0.45)
    print("fig3c grid (rows rot 50..90%, cols dice .80..95) of", len(w), "upright only", G0, "\n", G)
    save(fig, "fig3")


# ---------------------------------------------------------------- Fig 4: what predicts failure
def fig4():
    t = pd.read_csv(OUT / "assumption_failure_tests.csv")
    t = t[(t.role == "primary") & (t.variant == "primary")].set_index("test")
    pairs = pd.read_csv(OUT / "assumption_failure_pairs.csv")
    pairs = pairs[pairs.variant == "primary"]
    tr = pd.read_csv(OUT / "transfer.csv")
    fig = plt.figure(figsize=(W2, 66 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.15, 1.5], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    rows = [("a1", "Pose-prior strength →\norientation drop", "Cliff's δ"),
            ("c1", "Intensity assumptions →\nboundary catastrophes (nHD95 > 0.10)", "Cliff's δ"),
            ("b1", "Phylogenetic distance →\nout-of-species Dice drop", "Spearman ρ")]
    for i, (k, lab, eff) in enumerate(rows):
        r = t.loc[k]
        sig = r.p_holm_primary < 0.05
        ax.errorbar(r.effect_value, i, xerr=[[r.effect_value - r.effect_ci_lo], [r.effect_ci_hi - r.effect_value]],
                    fmt="o", ms=3, color="#C0392B" if sig else "#555555", capsize=1.5, lw=0.8)
        ax.text(r.effect_value, i - 0.28, f"{eff} = {r.effect_value:.2f}, P = {r.p_holm_primary:.2g}",
                ha="center", va="bottom", fontsize=4.8)
    ax.axvline(0, color="#999999", lw=0.5)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Effect size (95% CI)")
    label(ax, "a", x=-0.95)
    ax = fig.add_subplot(gs[1])
    for s in SPECIES:
        d = pairs[pairs.target_species == s]
        ax.scatter(d.phylo_myr, d["drop"], s=5, color=SPC[s], alpha=0.7, lw=0, label=s)
    rho, _ = stats.spearmanr(pairs.phylo_myr, pairs["drop"])
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xlabel("Divergence from nearest claimed species (Myr)")
    ax.set_ylabel("Dice drop out of domain (failures = 0)")
    ax.text(0.03, 0.97, f"ρ = {rho:.2f}, n = {len(pairs)}", transform=ax.transAxes, va="top", fontsize=5.5)
    ax.legend(ncol=2, fontsize=4.8, loc="lower right", handletextpad=0.1, columnspacing=0.5, markerscale=1.2)
    label(ax, "b", x=-0.3)
    print(f"fig4b rho {rho:.3f} n {len(pairs)}")
    ax = fig.add_subplot(gs[2])
    fams = sorted(tr.family.unique())
    M = np.full((len(fams), len(SPECIES)), np.nan)
    inn = np.full_like(M, np.nan)
    for _, r in tr.iterrows():
        if r.target_species not in SPECIES:
            continue
        i, j = fams.index(r.family), SPECIES.index(r.target_species)
        if r.domain == "out_of_domain":
            M[i, j] = r.itt_dice_median
        elif r.domain == "in_domain":
            inn[i, j] = r.itt_dice_median
    im = ax.imshow(M, cmap="RdYlBu", vmin=0, vmax=1, aspect="auto")
    for i in range(len(fams)):
        for j in range(len(SPECIES)):
            txt = "" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}"
            if not np.isnan(inn[i, j]):
                txt += f"\n({inn[i, j]:.2f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=4.3)
    ax.set_xticks(range(len(SPECIES)), SPECIES, rotation=45, ha="right")
    ax.set_yticks(range(len(fams)), [FAMILY.get(f, f) for f in fams])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Median Dice out of domain (failures = 0);\nin parentheses: species declared in the pre-run registry",
                 fontsize=5)
    cb.ax.tick_params(labelsize=5)
    label(ax, "c", x=-0.15)
    save(fig, "fig4")


# ---------------------------------------------------------------- Fig 5: why papers miss it
BOUNDARY = ("hd", "hausdorff", "assd", "asd", "surface")


def metric_class(m):
    toks = [t.strip().lower() for t in str(m).split(";") if t.strip()]
    if not toks or toks[0] in ("not_reported", "nan"):
        return "Not reported"
    if toks[0] == "none":
        return "No mask metric"
    if any(t.startswith(BOUNDARY) or any(b in t for b in ("hausdorff", "surface")) for t in toks):
        return "Overlap + boundary"
    return "Overlap or volume only"


def fig5():
    # evaluation practice of the 36 benchmarked methods, from their own papers, every value with a verbatim quote
    e = pd.read_csv(REPO / "benchmark" / "audit" / "eval_audit.csv").fillna("")
    fig = plt.figure(figsize=(W2, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 0.6, 1.0], wspace=1.0)
    ax = fig.add_subplot(gs[0])
    orient_map = {"yes": "Tested", "no": "Not tested", "not_reported": "Not reported"}
    indep_map = {"independent": "Independent", "no_training": "No training data", "overlapping": "Overlap / same-cohort CV",
                 "same_cohort_cv": "Overlap / same-cohort CV", "unclear": "Unclear"}
    gt_map = {"manual": "Manual", "tool_derived": "Tool-derived", "none": "None", "not_reported": "Not reported"}
    fields = [("Tested in more than\none head orientation", e.orientation_tested.str.strip().map(orient_map),
               ["Tested", "Not tested", "Not reported"]),
              ("Test data independent\nof training data", e.test_independence.str.strip().map(indep_map),
               ["Independent", "No training data", "Overlap / same-cohort CV", "Unclear"]),
              ("Reference masks", e.gt_type.str.strip().map(gt_map),
               ["Manual", "Tool-derived", "None", "Not reported"]),
              ("Mask accuracy metrics", e.metrics.map(metric_class),
               ["Overlap + boundary", "Overlap or volume only", "No mask metric", "Not reported"])]
    good, part, bad, grey = "#1B7837", "#ACD39E", "#C0392B", "#F4A582"
    cols = {"Tested": good, "Independent": good, "Manual": good, "Overlap + boundary": good,
            "No training data": part, "Tool-derived": part, "Overlap or volume only": part,
            "Not tested": bad, "Overlap / same-cohort CV": bad, "None": bad, "No mask metric": bad,
            "Unclear": grey, "Not reported": grey}
    for i, (lab, ser, cats) in enumerate(fields):
        left = 0
        for c in cats:
            n = int((ser == c).sum())
            if n == 0:
                continue
            ax.barh(i, n, left=left, color=cols[c], height=0.6, edgecolor="white", lw=0.3)
            ax.text(left + n / 2, i, f"{c}\n{n}" if n >= 9 else str(n), ha="center", va="center", fontsize=4.3,
                    color="white" if cols[c] in (good, bad) else "k")
            left += n
        assert left == len(e), (lab, ser.value_counts(dropna=False).to_dict())
        print("fig5a", lab.replace("\n", " "), ser.value_counts().to_dict())
    ax.set_yticks(range(len(fields)), [f[0] for f in fields])
    ax.invert_yaxis()
    ax.set_xlim(0, len(e))
    ax.set_xlabel(f"Benchmarked methods, as evaluated in their own papers (n = {len(e)})")
    ax.legend(handles=[Patch(color=good, label="Good practice"), Patch(color=part, label="Partial / not applicable"),
                       Patch(color=bad, label="Not done"), Patch(color=grey, label="Unclear / not reported")],
              loc="upper left", bbox_to_anchor=(0, -0.25), ncol=4, handlelength=1, fontsize=5)
    label(ax, "a", x=-0.45)
    # b: circularity premium
    txt = (REPO / "benchmark" / "audit" / "CIRCULARITY_PREMIUM.md").read_text()
    prem = [(float(a), float(b)) for a, b in re.findall(r"\|\s*sub-\d+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", txt)]
    ax = fig.add_subplot(gs[1])
    for a, b in prem:
        ax.plot([0, 1], [a, b], color="#777777", lw=0.5, marker="o", ms=2)
    ax.set_xticks([0, 1], ["Trained on\ntest data", "Not trained\non test data"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("Dice (rat, BEN)")
    d = np.mean([a - b for a, b in prem])
    ax.text(0.5, 1.02, f"+{d:.3f} Dice (n = {len(prem)})", transform=ax.transAxes, ha="center", fontsize=5.5)
    label(ax, "b", x=-0.55)
    print(f"fig5b premium n {len(prem)} mean {d:.3f}")
    # c: GT conventions disagree
    cv = pd.read_csv(OUT / "conventions_icv_proxy.csv")
    names = {("MRBrainS18", "brain_only_no_extracerebral_csf", "icv_union"): "Human (MRBrainS18):\nbrain only vs ICV",
             ("Mindboggle101", "tight", "rederived"): "Human (Mindboggle):\ntight vs re-derived",
             ("czeibert2019_labelmap", "label_union", "envelope"): "Dog:\nlabel union vs envelope",
             ("na216", "noshell", "withshell"): "Marmoset:\nno CSF shell vs with shell",
             ("na216", "noshell", "atlasunion"): "Marmoset:\nno CSF shell vs atlas union"}
    cv["pair"] = [names.get((d, a, b)) for d, a, b in zip(cv.dataset, cv.convention_a, cv.convention_b)]
    cv = cv[(cv.status == "ok") & cv.pair.notna()]
    ax = fig.add_subplot(gs[2])
    order = cv.groupby("pair").ratio_a_over_b.median().sort_values().index.tolist()
    for i, p in enumerate(order):
        d = cv[cv.pair == p].ratio_a_over_b
        ax.scatter(d, np.full(len(d), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(d)), s=3,
                   color="#555555", alpha=0.6, lw=0)
        ax.plot([d.median()] * 2, [i - 0.3, i + 0.3], color="#C0392B", lw=1)
    ax.axvline(1, color="#999999", lw=0.5)
    ax.set_yticks(range(len(order)), order, fontsize=5)
    ax.set_xlabel("Volume ratio between two ground-truth\ndefinitions of the same brain")
    label(ax, "c", x=-0.95)
    print("fig5c", cv.groupby("pair").ratio_a_over_b.median().round(3).to_dict())
    save(fig, "fig5")


# ---------------------------------------------------------------- Fig 6: downstream
def fig6():
    s = pd.read_csv(OUT / "downstream_summary_v2.csv")
    s = s[s.n_scored > 0].sort_values("delta_mean")
    c = pd.read_csv(OUT / "downstream_cells_v2.csv")
    c = c[c.mask_status == "ok"].dropna(subset=["mask_dice", "delta_label_dice_vs_gt"])
    fig = plt.figure(figsize=(W2, 75 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(s))
    for i, (_, r) in enumerate(s.iterrows()):
        ind = r.domain == "in_domain"
        col = "#08519C" if ind else "#E69F00"
        ax.errorbar(i, r.delta_mean, yerr=[[r.delta_mean - r.delta_ci_lo], [r.delta_ci_hi - r.delta_mean]],
                    fmt="o", ms=2.5, color=col, mfc=col if ind else "white", capsize=1, lw=0.6)
        if r.wilcoxon_p_holm < 0.05:
            ax.text(i, r.delta_ci_hi + 0.01, "*", ha="center", fontsize=6)
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xticks(x, [m + ("†" if gd else "") for m, gd in zip(s.method, s.circ_guard)], rotation=90, fontsize=5)
    ax.set_ylabel("Change in label-transfer Dice\nvs ground-truth mask (mean, bootstrap 95% CI)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#08519C", ms=3,
                              label="Declared human tool, all 100 subjects"),
                       Line2D([], [], marker="o", ls="", color="#E69F00", mfc="white", ms=3,
                              label="Other tool, 10 subjects"),
                       Line2D([], [], ls="", marker="$*$", color="k", ms=4, label="P < 0.05")],
              loc="lower right", handlelength=1)
    label(ax, "a", x=-0.12)
    ax = fig.add_subplot(gs[1])
    c = c[c.circ_guard == 0]
    for dom, col in (("in_domain", "#08519C"), ("out_of_domain", "#E69F00")):
        d = c[c.domain == dom]
        ax.scatter(d.mask_dice, d.delta_label_dice_vs_gt, s=2, color=col, alpha=0.4, lw=0)
    rho, _ = stats.spearmanr(c.mask_dice, c.delta_label_dice_vs_gt)
    ax.set_xlabel("Mask Dice")
    ax.set_ylabel("Change in label-transfer Dice")
    ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}, n = {len(c)}", transform=ax.transAxes, va="top", fontsize=5.5)
    label(ax, "b", x=-0.3)
    nin = s[(s.domain == "in_domain")]
    print(f"fig6 in-domain methods {len(nin)} sig {(nin.wilcoxon_p_holm < 0.05).sum()}; pooled rho {rho:.3f} n {len(c)}")
    save(fig, "fig6")


for f in (fig1, fig2, fig3, fig4, fig5, fig6):
    f()
