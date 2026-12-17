"""Review-grade figures from review_*.csv -> results/figures_human/.
  fig_review_forest.png     Dice +/- 95% CI (forest)
  fig_review_pareto.png     accuracy vs runtime (Pareto)
  fig_review_sitegap.png    site/vendor generalization gap
  fig_review_lifespan.png   infant vs adult Dice
  fig_review_volerr.png     downstream brain-volume error
"""
import csv, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
R = "/home/athshah/mammalian-brain-extraction-review/benchmark/results"
OUT = f"{R}/figures_human"; os.makedirs(OUT, exist_ok=True)
FAM = {"fsl_bet":"classical","bet2":"classical","fs_watershed":"classical","robex":"hybrid",
       "ants":"template","deepbet":"DL","hdbet":"DL","synthstrip":"DL","brainchop":"DL",
       "evac":"DL","pumba":"foundation"}
C = {"classical":"#E69F00","hybrid":"#56B4E9","template":"#009E73","DL":"#0072B2","foundation":"#CC79A7"}
col = lambda m: C.get(FAM.get(m), "#999")
def rd(f): return list(csv.DictReader(open(f"{R}/{f}"))) if os.path.exists(f"{R}/{f}") else []

# 1. forest (Dice + CI)
d = rd("review_multimetric_ci.csv")
if d:
    d = sorted(d, key=lambda r: float(r["dice_mean"]))
    y = np.arange(len(d)); mu=[float(r["dice_mean"]) for r in d]
    lo=[float(r["dice_lo"]) for r in d]; hi=[float(r["dice_hi"]) for r in d]
    fig, ax = plt.subplots(figsize=(6.5, 0.42*len(d)+1))
    ax.errorbar(mu, y, xerr=[np.array(mu)-lo, np.array(hi)-mu], fmt="o", color="#333",
                ecolor="#888", capsize=3, ms=0)
    for i,r in enumerate(d):
        ax.plot(mu[i], i, "o", color=col(r["method"]), ms=8, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([r["method"] for r in d])
    ax.set_xlabel("Dice (in-domain) with bootstrap 95% CI"); ax.set_xlim(0.82,1.0)
    ax.set_title("Human Dice with 95% CI"); ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_review_forest.png",dpi=150); fig.savefig(f"{OUT}/fig_review_forest.pdf"); plt.close(fig)

# 2. pareto (runtime vs dice)
d = rd("review_runtime.csv")
if d:
    fig, ax = plt.subplots(figsize=(6.5,5))
    for r in d:
        x=float(r["median_s"]); yv=float(r["dice_mean"])
        ax.scatter(x,yv,color=col(r["method"]),s=70,edgecolor="k",lw=.4,zorder=3)
        ax.annotate(r["method"],(x,yv),fontsize=8,xytext=(4,3),textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("median runtime per volume (s, log)")
    ax.set_ylabel("Dice (in-domain)"); ax.set_title("Accuracy vs compute (Pareto)")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_review_pareto.png",dpi=150); fig.savefig(f"{OUT}/fig_review_pareto.pdf"); plt.close(fig)

# 3. site gap
d = rd("review_site_gap.csv")
if d:
    d=sorted(d,key=lambda r: float(r["gap_dice"]))
    fig,ax=plt.subplots(figsize=(6,0.4*len(d)+1))
    ax.barh(range(len(d)),[float(r["gap_dice"]) for r in d],
            color=[col(r["method"]) for r in d],edgecolor="k",lw=.4)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([r["method"] for r in d])
    ax.set_xlabel("Dice gap across CC359 vendor x field (max-min)")
    ax.set_title("Site/scanner generalization gap"); ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_review_sitegap.png",dpi=150); fig.savefig(f"{OUT}/fig_review_sitegap.pdf"); plt.close(fig)

# 4. lifespan infant vs adult
d = rd("review_lifespan.csv")
if d:
    d=sorted(d,key=lambda r: float(r["dice_infant"]))
    y=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(6.5,0.42*len(d)+1))
    for i,r in enumerate(d):
        ai=float(r["dice_infant"]); ad=float(r["dice_adult"])
        ax.plot([ai,ad],[i,i],"-",color="#ccc",zorder=1)
        ax.plot(ai,i,"o",color="#d62728",ms=7,zorder=3)
        ax.plot(ad,i,"o",color="#2ca02c",ms=7,zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([r["method"] for r in d])
    ax.set_xlabel("Dice"); ax.set_title("Lifespan: infant (red) vs adult (green)")
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_review_lifespan.png",dpi=150); fig.savefig(f"{OUT}/fig_review_lifespan.pdf"); plt.close(fig)

# 5. downstream volume error
d = rd("review_volume_error.csv")
if d:
    d=sorted(d,key=lambda r: float(r["vol_err_pct_median"]))
    fig,ax=plt.subplots(figsize=(6,0.4*len(d)+1))
    ax.barh(range(len(d)),[float(r["vol_err_pct_median"]) for r in d],
            color=[col(r["method"]) for r in d],edgecolor="k",lw=.4)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([r["method"] for r in d])
    ax.set_xlabel("median brain-volume error (%)")
    ax.set_title("Downstream impact: intracranial-volume error"); ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_review_volerr.png",dpi=150); fig.savefig(f"{OUT}/fig_review_volerr.pdf"); plt.close(fig)

print("review figures ->", OUT)
