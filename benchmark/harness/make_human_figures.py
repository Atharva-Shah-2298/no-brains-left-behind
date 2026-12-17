"""Human brain-extraction figures from the grg1 sweep.

Reads canonical raw CSVs (results/raw/) + manifest, emits to results/figures_human/:
  fig_human_leaderboard.{pdf,png}  — per-method mean Dice, colored by family
  fig_human_heatmap.{pdf,png}      — method x dataset mean Dice
  fig_human_orientation.{pdf,png}  — canonical vs worst-orientation Dice (if raw_battery/ exists)
Robust to partial data. Colorblind-safe Wong palette.
"""
import csv, glob, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10})

BENCH = "/home/athshah/mammalian-brain-extraction-review/benchmark"
RAW = f"{BENCH}/results/raw"
RAWB = f"{BENCH}/results/raw_battery"
MAN = f"{BENCH}/results/human_subjects.tsv"
OUT = f"{BENCH}/results/figures_human"
os.makedirs(OUT, exist_ok=True)

# same modality-applicability as summarize_human.py (headline = in-domain only)
T1_ONLY = {"evac", "robex", "fs_watershed", "ants", "deepbet"}
STRUCTURAL = {"T1w", "T2w", "PDw", "FLAIR"}


def applicable(method, modality):
    return (modality == "T1w") if method in T1_ONLY else (modality in STRUCTURAL)


FAMILY = {
    "fsl_bet": "classical", "bet2": "classical", "fs_watershed": "classical",
    "afni_3dskullstrip": "classical", "robex": "hybrid", "ants": "template",
    "deepbet": "DL", "hdbet": "DL", "synthstrip": "DL", "brainchop": "DL",
    "evac": "DL", "fastsurfer": "DL", "brainmage": "DL", "deepbrain": "DL", "pumba": "foundation",
}
WONG = {"classical": "#E69F00", "hybrid": "#56B4E9", "template": "#009E73",
        "DL": "#0072B2", "foundation": "#CC79A7", "other": "#999999"}


def load_meta():
    m = {}
    with open(MAN) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            m[r["subject_id"]] = r
    return m


def canonical_cells(meta):
    cells = []
    for path in glob.glob(f"{RAW}/*.csv"):
        base = os.path.basename(path)[:-4]
        if "__" not in base:
            continue
        method, subject = base.split("__", 1)
        if subject not in meta:
            continue
        try:
            rows = list(csv.DictReader(open(path)))
        except Exception:
            continue
        can = [x for x in rows if x.get("orientation") == "axis_00"] or rows[:1]
        if not can:
            continue
        try:
            dice = float(can[0]["dice"])
        except Exception:
            dice = 0.0
        if not applicable(method, meta[subject].get("modality", "T1w")):
            continue
        cells.append((method, subject, meta[subject]["dataset"], dice))
    return cells


def fig_leaderboard(cells):
    by_m = defaultdict(list)
    for method, _s, _d, dice in cells:
        by_m[method].append(dice)
    methods = sorted(by_m, key=lambda k: np.mean(by_m[k]))
    means = [np.mean(by_m[m]) for m in methods]
    stds = [np.std(by_m[m]) for m in methods]
    cols = [WONG.get(FAMILY.get(m, "other"), "#999999") for m in methods]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(methods) + 1.2))
    y = np.arange(len(methods))
    ax.barh(y, means, xerr=stds, color=cols, edgecolor="black", linewidth=0.4,
            error_kw=dict(ecolor="#444", lw=0.8, capsize=2))
    for i, (mu, n) in enumerate(zip(means, (len(by_m[m]) for m in methods))):
        ax.text(min(mu + 0.01, 0.99), i, f"{mu:.3f} (n={n})", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(methods)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Dice vs ground-truth mask (canonical orientation)")
    ax.set_title("Human brain extraction — canonical Dice by method")
    handles = [plt.Rectangle((0, 0), 1, 1, color=WONG[k]) for k in
               ["classical", "hybrid", "template", "DL", "foundation"]]
    ax.legend(handles, ["classical", "hybrid", "template", "DL", "foundation"],
              loc="lower right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_human_leaderboard.pdf")
    fig.savefig(f"{OUT}/fig_human_leaderboard.png", dpi=150); plt.close(fig)


def fig_heatmap(cells):
    by_md = defaultdict(list)
    for method, _s, ds, dice in cells:
        by_md[(method, ds)].append(dice)
    methods = sorted({c[0] for c in cells}, key=lambda m: -np.mean([d for me, _s, _d, d in cells if me == m]))
    datasets = sorted({c[2] for c in cells})
    M = np.full((len(methods), len(datasets)), np.nan)
    for i, m in enumerate(methods):
        for j, d in enumerate(datasets):
            v = by_md.get((m, d))
            if v:
                M[i, j] = np.mean(v)
    fig, ax = plt.subplots(figsize=(1.1 * len(datasets) + 2.5, 0.42 * len(methods) + 1.2))
    im = ax.imshow(M, cmap="viridis", vmin=0.6, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(datasets))); ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
    for i in range(len(methods)):
        for j in range(len(datasets)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < 0.85 else "black", fontsize=7)
    ax.set_title("Human Dice — method x dataset")
    fig.colorbar(im, ax=ax, label="mean Dice", fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_human_heatmap.pdf")
    fig.savefig(f"{OUT}/fig_human_heatmap.png", dpi=150); plt.close(fig)


def fig_orientation():
    if not os.path.isdir(RAWB):
        return
    by_m_can, by_m_worst = defaultdict(list), defaultdict(list)
    for path in glob.glob(f"{RAWB}/*.csv"):
        base = os.path.basename(path)[:-4]
        if "__" not in base:
            continue
        method = base.split("__", 1)[0]
        try:
            rows = list(csv.DictReader(open(path)))
        except Exception:
            continue
        dices = [float(r["dice"]) for r in rows if r.get("dice") not in (None, "", "inf")]
        can = [float(r["dice"]) for r in rows if r.get("orientation") == "axis_00"]
        if not dices or not can:
            continue
        by_m_can[method].append(can[0]); by_m_worst[method].append(min(dices))
    if not by_m_can:
        return
    methods = sorted(by_m_can)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="#bbb", lw=0.8)
    for m in methods:
        x = np.mean(by_m_can[m]); y = np.mean(by_m_worst[m])
        c = WONG.get(FAMILY.get(m, "other"), "#999")
        ax.scatter(x, y, color=c, s=60, edgecolor="black", lw=0.4, zorder=3)
        ax.annotate(m, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("canonical-orientation Dice"); ax.set_ylabel("worst-orientation Dice")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_title("Orientation brittleness (human) — canonical vs worst")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_human_orientation.pdf")
    fig.savefig(f"{OUT}/fig_human_orientation.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    meta = load_meta()
    cells = canonical_cells(meta)
    print(f"canonical cells: {len(cells)}")
    if cells:
        fig_leaderboard(cells); fig_heatmap(cells)
    fig_orientation()
    print(f"figures -> {OUT}")
