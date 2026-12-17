"""Build the human QC overlay set + swipe-app index (grg1).

For each selected (method, subject) canonical cell: re-run the grg1 wrapper once on the
native image (canonical best-orientation = axis_00, so no reorientation), render a 3-plane
overlay PNG (MRI gray + method mask red + GT green), and emit qc/overlays_human/<cell>.png.
Then inject the cell manifest into qc/index_template_v2.html -> qc/index_human.html.

Selection:
  --select suspects   cells with canonical Dice < --thresh (default 0.90)   [default]
  --select sample     N random cells per method (--sample-per-method)
  --select all        every scored cell
  --select failures   only ok=0 / empty-mask cells
Add --plus-sample K to append K random high-Dice cells per method (spot-check).
"""
from __future__ import annotations
import argparse, csv, glob, json, os, random, subprocess, tempfile
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

BENCH = Path("/home/athshah/mammalian-brain-extraction-review/benchmark")
RAW = BENCH / "results" / "raw"
MAN = BENCH / "results" / "human_subjects.tsv"
METHODS = BENCH / "methods_grg1"
QC = BENCH.parent / "qc"
OVDIR = QC / "overlays_human"
GPU = {"synthstrip", "deepbet", "hdbet", "brainchop"}


def _dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def render(mri, pred, gt, title, out_png, failed=False):
    ref = gt if gt.any() else pred
    ctr = np.array(np.nonzero(ref)).mean(1).astype(int) if ref.any() else np.array(mri.shape) // 2
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    planes = [(mri[ctr[0]], gt[ctr[0]], pred[ctr[0]]),
              (mri[:, ctr[1]], gt[:, ctr[1]], pred[:, ctr[1]]),
              (mri[:, :, ctr[2]], gt[:, :, ctr[2]], pred[:, :, ctr[2]])]
    for a, (im, g, p) in zip(ax, planes):
        a.imshow(np.rot90(im), cmap="gray")
        if g.any(): a.contour(np.rot90(g), levels=[0.5], colors="lime", linewidths=1.0)
        if p.any(): a.contour(np.rot90(p), levels=[0.5], colors="red", linewidths=1.0)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title, fontsize=11, color=("#d62728" if failed else "black"),
                 fontweight=("bold" if failed else "normal"))
    if failed:
        for sp in ax:
            for s in sp.spines.values(): s.set_visible(True); s.set_color("#d62728"); s.set_linewidth(3)
        fig.patch.set_edgecolor("#d62728"); fig.patch.set_linewidth(6)
    plt.tight_layout()
    plt.savefig(out_png, dpi=90, bbox_inches="tight", facecolor=("#ffecec" if failed else "white"))
    plt.close(fig)


def render_cell(cell):
    method, sub, meta, scored = cell
    out_png = OVDIR / f"{method}__{sub}.png"
    if out_png.exists():
        return dict(id=f"{method}__{sub}", method=method, subject=sub, species="human", dataset=meta["dataset"], modality=meta.get("modality", "T1w"),
                    scored=round(scored, 4), img=f"overlays_human/{method}__{sub}.png", status="scored")
    img = nib.load(meta["image_path"]); mri = np.asanyarray(img.dataobj).astype(float)
    if mri.ndim > 3: mri = mri[..., 0]
    gt = np.asanyarray(nib.load(meta["gt_path"]).dataobj) > 0.5
    pred = np.zeros(gt.shape, bool); status = "ok"
    with tempfile.TemporaryDirectory() as td:
        outp = Path(td) / "mask.nii.gz"
        cmd = ["bash", str(METHODS / f"run_{method}.sh"), meta["image_path"], str(outp)]
        if method in GPU: cmd.append("--gpu")
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            if r.returncode == 0 and outp.exists():
                pred = np.asanyarray(nib.load(outp).dataobj) > 0.5
                if pred.sum() == 0: status = "empty_mask"
            else:
                status = f"failed_rc{r.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
    shown = _dice(pred, gt); ok = status == "ok" and pred.sum() > 0
    if ok:
        title = f"{method} | {meta['dataset']} {meta.get('modality','T1w')} | {sub} | Dice={shown:.3f}  (red=mask, green=GT)"
        if scored == scored and abs(shown - scored) > 0.02:
            title += f"\n!! disagrees with scored {scored:.3f}"
    else:
        title = f"!! {method} | {sub} | NO MASK ({status}) - green=GT only. scored={scored:.3f}"
    OVDIR.mkdir(parents=True, exist_ok=True)
    render(mri, pred, gt, title, out_png, failed=not ok)
    return dict(id=f"{method}__{sub}", method=method, subject=sub, species="human", dataset=meta["dataset"], modality=meta.get("modality", "T1w"),
                scored=round(scored, 4), img=f"overlays_human/{method}__{sub}.png",
                status=("scored" if ok else "cannot"))


def write_index(manifest):
    manifest.sort(key=lambda r: (r["method"], (r["scored"] if r["scored"] is not None else 1.0)))
    cards_path = BENCH / "results" / "method_cards.json"
    cards = json.loads(cards_path.read_text()) if cards_path.exists() else {}
    tpl = (QC / "index_template_v2.html").read_text()
    tpl = tpl.replace("__CELLS__", json.dumps(manifest)).replace("__CARDS__", json.dumps(cards))
    (QC / "index_human.html").write_text(tpl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", choices=["suspects", "sample", "all", "failures"], default="suspects")
    ap.add_argument("--thresh", type=float, default=0.90)
    ap.add_argument("--sample-per-method", type=int, default=15)
    ap.add_argument("--plus-sample", type=int, default=0, help="append K random good cells per method")
    ap.add_argument("--methods", default="", help="restrict to these methods")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rebuild-only", action="store_true",
                    help="don't render; rebuild index_human.html from existing overlays_human/*.png")
    args = ap.parse_args()
    random.seed(12345)

    meta = {r["subject_id"]: r for r in csv.DictReader(open(MAN, newline=""), delimiter="\t")}
    only = set(m.strip() for m in args.methods.split(",") if m.strip())
    # scored Dice per cell (for labels / selection)
    scoredmap = {}
    for p in glob.glob(str(RAW / "*.csv")):
        b = os.path.basename(p)[:-4]
        if "__" not in b: continue
        m, s = b.split("__", 1)
        if s not in meta: continue
        rows = list(csv.DictReader(open(p)))
        c = [x for x in rows if x.get("orientation") == "axis_00"] or rows[:1]
        if c:
            scoredmap[(m, s)] = (float(c[0]["dice"]), float(c[0].get("ok", 0)) == 1.0)

    if args.rebuild_only:
        manifest = []
        for png in sorted(glob.glob(str(OVDIR / "*.png"))):
            b = os.path.basename(png)[:-4]
            if "__" not in b: continue
            m, s = b.split("__", 1)
            if s not in meta or (only and m not in only): continue
            d = scoredmap.get((m, s), (float("nan"), True))[0]
            manifest.append(dict(id=b, method=m, subject=s, species="human",
                                 dataset=meta[s]["dataset"], modality=meta[s].get("modality", "T1w"),
                                 scored=(round(d, 4) if d == d else None),
                                 img=f"overlays_human/{b}.png", status="scored"))
        write_index(manifest)
        print(f"rebuilt index from {len(manifest)} existing overlays -> {QC/'index_human.html'}")
        return

    scored = [(m, s, meta[s], d, ok) for (m, s), (d, ok) in scoredmap.items()
              if not only or m in only]

    chosen = []
    if args.select == "all":
        chosen = scored
    elif args.select == "failures":
        chosen = [c for c in scored if not c[4] or c[3] == 0.0]
    elif args.select == "suspects":
        chosen = [c for c in scored if c[3] < args.thresh]
    elif args.select == "sample":
        bym = defaultdict(list)
        for c in scored: bym[c[0]].append(c)
        for m, cs in bym.items(): chosen += random.sample(cs, min(args.sample_per_method, len(cs)))
    if args.plus_sample:
        bym = defaultdict(list)
        for c in scored:
            if c[3] >= args.thresh: bym[c[0]].append(c)
        for m, cs in bym.items(): chosen += random.sample(cs, min(args.plus_sample, len(cs)))
    # dedupe, drop the ok flag for rendering
    seen = set(); cells = []
    for m, s, mt, d, ok in chosen:
        if (m, s) in seen: continue
        seen.add((m, s)); cells.append((m, s, mt, d))
    if args.limit: cells = cells[:args.limit]
    print(f"selected {len(cells)} cells (mode={args.select})")

    manifest = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for i, rec in enumerate(ex.map(render_cell, cells), 1):
            manifest.append(rec)
            if i % 50 == 0: print(f"  rendered {i}/{len(cells)}", flush=True)

    write_index(manifest)
    print(f"overlays -> {OVDIR}\napp -> {QC/'index_human.html'}  ({len(manifest)} cells)")


if __name__ == "__main__":
    main()
