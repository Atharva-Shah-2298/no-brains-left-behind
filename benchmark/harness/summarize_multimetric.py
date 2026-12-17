"""Multi-metric human leaderboard (headline, in-domain): Dice, HD95, ASSD, sensitivity,
specificity, over-inclusion ratio (pred/GT). Argues 'Dice alone is not enough'.
Writes results/human_multimetric_summary.csv."""
import csv, glob, os
from collections import defaultdict
import numpy as np
BENCH="/home/athshah/mammalian-brain-extraction-review/benchmark"
RAW=f"{BENCH}/results/raw"; MAN=f"{BENCH}/results/human_subjects.tsv"
meta={r["subject_id"]:r for r in csv.DictReader(open(MAN,newline=""),delimiter="\t")}
T1_ONLY={"evac","robex","fs_watershed","ants","deepbet"}; STRUCT={"T1w","T2w","PDw","FLAIR"}
ap=lambda m,mod: mod=="T1w" if m in T1_ONLY else mod in STRUCT
agg=defaultdict(lambda: defaultdict(list))
for p in glob.glob(f"{RAW}/*.csv"):
    b=os.path.basename(p)[:-4]
    if "__" not in b: continue
    m,s=b.split("__",1)
    if s not in meta or not ap(m,meta[s].get("modality","T1w")): continue
    rows=list(csv.DictReader(open(p))); c=[x for x in rows if x.get("orientation")=="axis_00"] or rows[:1]
    if not c: continue
    r=c[0]
    try:
        if float(r.get("ok",0))!=1.0: continue
        for k in ("dice","hd95_mm","assd_mm","sensitivity","specificity"): agg[m][k].append(float(r[k]))
        pv,gv=float(r["pred_voxels"]),float(r["gt_voxels"])
        if gv>0: agg[m]["overinc"].append(pv/gv)
    except: pass
med=lambda x:np.median([v for v in x if np.isfinite(v)]) if x else float("nan")
hdr=["method","n","dice","hd95_mm","assd_mm","sensitivity","specificity","pred_over_gt"]
rows=[]
for m in sorted(agg, key=lambda k:-med(agg[k]['dice'])):
    a=agg[m]; rows.append([m,len(a['dice']),f"{med(a['dice']):.4f}",f"{med(a['hd95_mm']):.2f}",
        f"{med(a['assd_mm']):.2f}",f"{med(a['sensitivity']):.4f}",f"{med(a['specificity']):.4f}",f"{med(a['overinc']):.3f}"])
print(("{:<13}"+"{:>8}"*7).format(*hdr))
for r in rows: print(("{:<13}"+"{:>8}"*7).format(*r))
out=f"{BENCH}/results/human_multimetric_summary.csv"
csv.writer(open(out,"w",newline="")).writerows([hdr]+rows)
print("->",out)
