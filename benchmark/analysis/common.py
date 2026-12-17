"""Shared loaders and statistics for the cross-species v2 analyses (benchmark/analysis/).

Nothing here runs inference. Everything reads files written by the harness:

  raw cells      ~/bex_results/raw_grg1/{canonical,battery36}/<method>__<dataset>__<subject_id>.csv  (grg1 sweep)
                 benchmark/results/raw{,_battery}/<method>__<subject_id>.csv                       (v1 human)
                 (schema: harness/run_method.py, one row per orientation; canonical row = axis_00)
  manifests      ~/bex_data/human/manifest.tsv, ~/bex_data/<species>/<dataset>/manifest.tsv
                 (relative image/mask paths are resolved against the manifest's directory)
  registry       benchmark/harness/registry_grg1.py (claimed species -> in_domain / out_of_domain,
                 skip -> skipped_by_design); imported read-only
  circularity    benchmark/audit/circularity_table.csv (PROTOCOL §7)
  battery subset benchmark/protocol/battery5_subjects.tsv (PROTOCOL §3 as amended 2026-12-10: 5 per dataset,
                 36 orientations; slow methods ran on the battery3 subset of it)

PROTOCOL §5 status taxonomy per cell: ok | failed_crash | failed_timeout | failed_empty (pred < 1% GT) |
skipped_by_design | infra_missing. While the sweep runs, an applicable cell with no raw file is `pending`
(it becomes infra_missing only with --final). Failure rate = failed_* / (ok + failed_*).
"""
from __future__ import annotations

import csv
import glob
import itertools
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# keep every analysis on <= 2 cores while the sweep runs
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HOME = Path.home()
REPO = Path(os.environ.get("BEX_REPO", Path(__file__).resolve().parents[2]))
BENCH = REPO / "benchmark"
HARNESS = BENCH / "harness"
ANALYSIS = BENCH / "analysis"
OUT_DEFAULT = ANALYSIS / "out"
RAW_V1 = BENCH / "results" / "raw"
RAWB_V1 = BENCH / "results" / "raw_battery"
RAW_GRG1 = HOME / "bex_results" / "raw_grg1"
MASKS = HOME / "bex_results" / "masks"
SWEEP_CELLS = HOME / "bex_results" / "sweep" / "cells.tsv"
DATA = HOME / "bex_data"
CIRC_TABLE = BENCH / "audit" / "circularity_table.csv"
BATTERY_SUBJECTS = BENCH / "protocol" / "battery5_subjects.tsv"
CROSSWALK = ANALYSIS / "method_crosswalk.csv"
EXTRACTION = REPO / "review" / "extraction.csv"
SEED = 12345

ALIAS = {"brainchop": "mindgrab"}
# PROTOCOL §10 deviations: subjects excluded before any v2 run (GT defects)
EXCLUDED = {("human", "Mindboggle101", "MB_Colin27-1")}
STATUSES = ["ok", "failed_crash", "failed_timeout", "failed_empty", "skipped_by_design", "infra_missing", "pending"]
FAILED = {"failed_crash", "failed_timeout", "failed_empty"}
TIER_GROUP = {"gold": "gold", "gold-corrected": "gold", "manual": "gold",
              "silver": "silver", "silver-derived": "silver", "semi": "silver",
              "survey": "survey"}
# GT conventions that must never be pooled with brain-only masks (PROTOCOL §2, §10)
CONVENTION = {"MRBrainS18": "icv_union_of_labels", "Mindboggle101": "brain_rederived_dilated",
              "czeibert2019_labelmap": "label_union_envelope", "na216": "marmoset_pseudogt",
              "na216_T2w": "marmoset_pseudogt",
              # mask = segm > 0: the unlabelled interhemispheric fissure stays outside (0.3-0.5% of brain
              # volume, an internal GT surface that boundary metrics count); SWEEP_LOG spot-check 2026-12-11
              "spota_neonatal": "label_union_fissure_open"}
STRESS_MODALITIES = {"MRA", "DWI", "EPI", "qT1"}
METRICS = ["dice", "jaccard", "hd95_mm", "hd95_vox", "nhd95", "assd_mm", "assd_vox", "sensitivity",
           "specificity", "pred_gt_ratio", "abs_vol_err_pct", "nsd1_vox", "nsd2_vox", "nsd1_mm", "nsd2_mm",
           "seconds"]
LOWER_BETTER = {"hd95_mm", "hd95_vox", "nhd95", "assd_mm", "assd_vox", "abs_vol_err_pct", "seconds"}


def norm_method(m: str) -> str:
    return ALIAS.get(m, m)


def fnum(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def finite(x) -> float:
    v = fnum(x)
    return v if math.isfinite(v) else float("nan")


# ------------------------------------------------------------------ registry
_REG = None


def registry():
    """(REGISTRY, applicable, ALIASES) from harness/registry_grg1.py, imported read-only."""
    global _REG
    if _REG is None:
        sys.path.insert(0, str(HARNESS))
        try:
            import registry_grg1 as r  # type: ignore
            _REG = (r.REGISTRY, r.applicable, r.ALIASES)
        except Exception as e:  # registry absent (e.g. local test) -> everything unknown
            print(f"[warn] registry_grg1 not importable ({e}); domain=unknown", file=sys.stderr)
            _REG = ({}, None, {})
        finally:
            sys.path.pop(0)
    return _REG


def domain_of(method: str, species: str) -> tuple[str, str]:
    """-> (domain, skip_reason). domain in in_domain | out_of_domain | skipped_by_design | unknown."""
    reg, applicable, _ = registry()
    if applicable is None or method not in reg:
        return "unknown", ""
    run, dom, reason = applicable(method, species)
    return (dom, "") if run else ("skipped_by_design", reason)


def role_of(method: str) -> str:
    reg, _, _ = registry()
    return reg.get(method, {}).get("role", "unknown")


def claimed_of(method: str) -> tuple:
    reg, _, _ = registry()
    return tuple(reg.get(method, {}).get("claimed", ()))


# ------------------------------------------------------------------ manifests
def _resolve(p: str, base: Path) -> str:
    if not p:
        return ""
    return p if os.path.isabs(p) else str((base / p).resolve())


def load_manifests(include_t2w: bool = False) -> dict:
    """{(species, dataset, subject_id): row} over the human manifest and every animal manifest.
    Paths are absolute; `gt_path` is filled from mask_path/gt_path."""
    files = [DATA / "human" / "manifest.tsv"]
    files += sorted(Path(p) for p in glob.glob(str(DATA / "*" / "*" / "manifest.tsv"))
                    if Path(p).parent.parent.name != "human")
    if include_t2w:
        files += sorted(Path(p) for p in glob.glob(str(DATA / "*" / "*" / "manifest_T2w.tsv")))
    out = {}
    for f in files:
        if not f.exists():
            continue
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                r = dict(r)
                r["species"] = r.get("species") or "human"
                r["image_path"] = _resolve(r.get("image_path", ""), f.parent)
                r["gt_path"] = _resolve(r.get("gt_path") or r.get("mask_path", ""), f.parent)
                r["modality"] = r.get("modality") or "T1w"
                r["_manifest"] = str(f)
                key = (r["species"], r["dataset"], r["subject_id"])
                if key in EXCLUDED:
                    continue
                if key in out and include_t2w and "T2w" in f.name:
                    key = (r["species"], r["dataset"] + "_T2w", r["subject_id"])
                    r["dataset"] = r["dataset"] + "_T2w"
                out[key] = r
    return out


def load_battery_subset() -> set:
    s = set()
    if BATTERY_SUBJECTS.exists():
        with BATTERY_SUBJECTS.open() as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                s.add((r["species"], r["dataset"], r["subject_id"]))
    return s


def stratum_of(dataset: str, modality: str, multi_modal: set) -> str:
    return f"{dataset}:{modality}" if dataset in multi_modal else dataset


# ------------------------------------------------------------------ geometry
def geometry(manifest: dict, cache: Path) -> dict:
    """{gt_path: dict(dx,dy,dz,nx,ny,nz,vox_mm3,diag_mm)} from GT headers only; cached as CSV."""
    import nibabel as nib
    geo = {}
    if cache.exists():
        with cache.open() as fh:
            for r in csv.DictReader(fh):
                geo[r["gt_path"]] = {k: float(v) for k, v in r.items() if k != "gt_path"}
    todo = sorted({r["gt_path"] for r in manifest.values() if r["gt_path"] and r["gt_path"] not in geo})
    new = 0
    for p in todo:
        if not os.path.exists(p):
            continue
        try:
            h = nib.load(p).header
            z = [float(x) for x in h.get_zooms()[:3]]
            n = [int(x) for x in h.get_data_shape()[:3]]
        except Exception:
            continue
        geo[p] = dict(dx=z[0], dy=z[1], dz=z[2], nx=n[0], ny=n[1], nz=n[2], vox_mm3=z[0] * z[1] * z[2],
                      diag_mm=float(np.sqrt(sum((a * b) ** 2 for a, b in zip(z, n)))))
        new += 1
    if new:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["gt_path", "dx", "dy", "dz", "nx", "ny", "nz", "vox_mm3", "diag_mm"])
            for p, g in sorted(geo.items()):
                w.writerow([p] + [g[k] for k in ("dx", "dy", "dz", "nx", "ny", "nz", "vox_mm3", "diag_mm")])
    return geo


# ------------------------------------------------------------------ circularity
def load_circularity(path: Path = CIRC_TABLE) -> dict:
    t = {}
    if path.exists():
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                t[(norm_method(r["method"]), r["species"], r["dataset"])] = r
    return t


def circ_lookup(table: dict, method: str, species: str, dataset: str) -> tuple[str, str, str]:
    """-> (status, basis, citation). Precedence: exact > (species,*) > (*,*). Default unknown."""
    for key in ((method, species, dataset), (method, species, "*"), (method, "*", "*")):
        if key in table:
            r = table[key]
            return r["status"], r.get("basis", ""), r.get("citation", "")
    return "unknown", "no audit entry", ""


# ------------------------------------------------------------------ raw cells
_RAW_GRG1 = re.compile(r"^(?P<m>[^_].*?)__(?P<ds>.+?)__(?P<s>.+)$")


def classify(row: dict) -> str:
    if fnum(row.get("ok")) == 1.0:
        p, g = fnum(row.get("pred_voxels")), fnum(row.get("gt_voxels"))
        if math.isfinite(p) and math.isfinite(g) and g > 0 and p < 0.01 * g:
            return "failed_empty"
        return "ok"
    err = (row.get("error") or "").lower()
    if "timeout" in err:
        return "failed_timeout"
    if "empty_prediction" in err:
        return "failed_empty"
    return "failed_crash"


def _read_rows(p: str) -> list:
    try:
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


def list_raw(source: str, mode: str = "canonical", raw_grg1: Path = RAW_GRG1, raw_v1: Path = RAW_V1,
             rawb_v1: Path = RAWB_V1, manifest: dict | None = None) -> dict:
    """{(method, species, dataset, subject_id): path}. grg1 names carry the dataset; v1 names are
    <method>__<subject_id> and get species/dataset from the human manifest."""
    out = {}
    if source == "grg1":
        d = raw_grg1 / mode
        idx = defaultdict(list)
        for k in (manifest or {}):
            idx[(k[1], k[2])].append(k[0])
        for p in glob.glob(str(d / "*.csv")):
            b = os.path.basename(p)[:-4]
            m = _RAW_GRG1.match(b)
            if not m:
                continue
            ds, s = m["ds"], m["s"]
            cands = idx.get((ds, s))
            sp = cands[0] if cands else None
            if sp is None:
                rows = _read_rows(p)
                sp = rows[0].get("species", "unknown") if rows else "unknown"
            out[(norm_method(m["m"]), sp, ds, s)] = p
    else:
        d = raw_v1 if mode == "canonical" else rawb_v1
        human = {k[2]: k for k in (manifest or {}) if k[0] == "human"}
        for p in glob.glob(str(d / "*.csv")):
            b = os.path.basename(p)[:-4]
            if "__" not in b:
                continue
            m, s = b.split("__", 1)
            k = human.get(s)
            if k is None:
                continue
            out[(norm_method(m), "human", k[1], s)] = p
    return out


def canonical_row(rows: list) -> dict | None:
    can = [r for r in rows if r.get("orientation") == "axis_00"] or rows[:1]
    return can[0] if can else None


def derive(rec: dict, geo: dict | None) -> None:
    """Add derived metrics in place: hd95/assd in GT voxels, nhd95 = HD95/cbrt(GT volume mm^3),
    pred/GT ratio, abs volume error %, ITT (failed -> Dice 0, HD95 = image diagonal)."""
    g = geo or {}
    vox = g.get("vox_mm3", float("nan"))
    mean_sp = float(np.mean([g["dx"], g["dy"], g["dz"]])) if g else float("nan")
    gtv = fnum(rec.get("gt_voxels"))
    pv = fnum(rec.get("pred_voxels"))
    rec["gt_ml"] = gtv * vox / 1000.0 if math.isfinite(gtv) and math.isfinite(vox) else float("nan")
    cb = (gtv * vox) ** (1 / 3) if math.isfinite(gtv) and math.isfinite(vox) else float("nan")
    if rec["status"] == "ok":
        for k in ("dice", "jaccard", "hd95_mm", "assd_mm", "sensitivity", "specificity", "seconds"):
            rec[k] = finite(rec.get(k))
        rec["hd95_vox"] = rec["hd95_mm"] / mean_sp
        rec["assd_vox"] = rec["assd_mm"] / mean_sp
        rec["nhd95"] = rec["hd95_mm"] / cb
        rec["pred_gt_ratio"] = pv / gtv if gtv else float("nan")
        rec["abs_vol_err_pct"] = abs(pv - gtv) / gtv * 100 if gtv else float("nan")
    else:
        for k in METRICS:
            rec[k] = float("nan")
        rec["seconds"] = finite(rec.get("seconds_raw"))
        if rec["status"] == "failed_empty" and math.isfinite(pv) and gtv:
            rec["pred_gt_ratio"] = pv / gtv
    if rec["status"] in ("ok",) or rec["status"] in FAILED:
        diag = g.get("diag_mm", float("nan"))
        rec["itt_dice"] = rec["dice"] if rec["status"] == "ok" else 0.0
        rec["itt_hd95_mm"] = rec["hd95_mm"] if rec["status"] == "ok" else diag
        rec["itt_nhd95"] = rec["itt_hd95_mm"] / cb if math.isfinite(cb) else float("nan")
    else:
        rec["itt_dice"] = rec["itt_hd95_mm"] = rec["itt_nhd95"] = float("nan")


def load_systematic(mode: str) -> set:
    """(method, dataset, subject) cells stopped by the futility rule before they ran (PROTOCOL §10 2026-12-10):
    no raw CSV exists, so status.py's cells.tsv (failed_timeout_systematic, from the grg1 ledger or a Slurm
    futility stop) is the record. They count as timeouts (ITT Dice 0), not as missing. mode: canonical | battery."""
    if not SWEEP_CELLS.exists():
        return set()
    with SWEEP_CELLS.open() as fh:
        return {(norm_method(r["method"]), r["dataset"], r["subject_id"]) for r in csv.DictReader(fh, delimiter="\t")
                if r["status"] == "failed_timeout_systematic" and ("battery" in r["stage"]) == (mode == "battery")}


def load_cells(source: str = "grg1", final: bool = False, out_dir: Path = OUT_DEFAULT,
               raw_grg1: Path = RAW_GRG1, raw_v1: Path = RAW_V1, include_t2w: bool = False,
               expect_methods: list | None = None, nsd_csv: Path | None = None) -> list:
    """One record per (method, subject) at standard orientation, PROTOCOL §5-§7 tags attached.

    Expected cells = (methods seen in the raw dir, or expect_methods) x (manifest subjects of every
    dataset seen in the raw dir). Missing applicable cells -> pending (infra_missing with final=True).
    """
    man = load_manifests(include_t2w)
    files = list_raw(source, "canonical", raw_grg1=raw_grg1, raw_v1=raw_v1, manifest=man)
    geo = geometry(man, out_dir / "geometry_cache.csv")
    circ = load_circularity()
    skipped = {}
    sk = raw_grg1 / "canonical" / "_skipped_by_design.tsv"
    if source == "grg1" and sk.exists():
        with sk.open() as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                skipped[(norm_method(r["method"]), r["species"], r["dataset"], r["subject_id"])] = r["reason"]
    nsd = load_nsd(nsd_csv) if nsd_csv else {}
    methods = sorted(set(expect_methods or []) | {k[0] for k in files})
    datasets = {(k[1], k[2]) for k in files}
    subjects = [k for k in man if (k[0], k[1]) in datasets]
    # orphan raw files (dataset/subject missing from the manifests) are kept, flagged no_manifest
    subjects += sorted({(k[1], k[2], k[3]) for k in files
                        if (k[1], k[2], k[3]) not in man and (k[1], k[2], k[3]) not in EXCLUDED})
    mods = defaultdict(set)
    for k in subjects:
        mods[k[1]].add(man.get(k, {}).get("modality", "T1w"))
    multi = {d for d, ms in mods.items() if len(ms) > 1}
    battery = load_battery_subset()
    sysc = load_systematic("canonical")
    cells = []
    for m in methods:
        for (sp, ds, s) in subjects:
            md = man.get((sp, ds, s), {})
            dom, reason = domain_of(m, sp)
            mod = md.get("modality", "T1w")
            st_c, basis, cite = circ_lookup(circ, m, sp, ds)
            rec = dict(source=source, method=m, species=sp, dataset=ds, subject=s, modality=mod,
                       stratum=stratum_of(ds, mod, multi), gt_tier=md.get("gt_tier", ""),
                       tier_group=TIER_GROUP.get(md.get("gt_tier", ""), "unknown"),
                       convention=CONVENTION.get(ds, "brain"), domain=dom, role=role_of(m),
                       circ_status=st_c, circ_guard=int(st_c in ("proven", "suspected")), circ_basis=basis,
                       circ_citation=cite, battery_subset=int((sp, ds, s) in battery),
                       no_manifest=int(not md), error="", raw_path="")
            p = files.get((m, sp, ds, s))
            g = geo.get(md.get("gt_path", ""))
            if p is None and source == "v1":
                continue  # v1 is a comparison set: its by-design gaps (T1-only tools, ANTs subsample) are not cells
            if p is None:
                if dom == "skipped_by_design" or (m, sp, ds, s) in skipped:
                    rec["status"] = "skipped_by_design"
                    rec["error"] = reason or skipped.get((m, sp, ds, s), "")
                elif source == "grg1" and (m, ds, s) in sysc:
                    rec["status"] = "failed_timeout"
                    rec["error"] = "timeout_systematic"
                else:
                    rec["status"] = "infra_missing" if final else "pending"
                derive(rec, g)
                cells.append(rec)
                continue
            r = canonical_row(_read_rows(p))
            rec["raw_path"] = p
            if r is None:
                rec["status"] = "failed_crash"
                rec["error"] = "unreadable raw csv"
                derive(rec, g)
                cells.append(rec)
                continue
            rec["status"] = classify(r)
            rec["error"] = (r.get("error") or "")[:200].replace("\n", " ")
            for k in ("dice", "jaccard", "hd95_mm", "assd_mm", "sensitivity", "specificity", "pred_voxels",
                      "gt_voxels", "seconds"):
                rec[k] = r.get(k, "")
            rec["seconds_raw"] = r.get("seconds", "")
            if not rec["gt_tier"]:
                rec["gt_tier"] = r.get("gt_tier", "")
                rec["tier_group"] = TIER_GROUP.get(rec["gt_tier"], "unknown")
            derive(rec, g)
            v = nsd.get((m, sp, ds, s))
            if v and rec["status"] == "ok":
                rec.update(v)
            cells.append(rec)
    return cells


def load_nsd(path: Path) -> dict:
    out = {}
    if path and Path(path).exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                out[(norm_method(r["method"]), r["species"], r["dataset"], r["subject"])] = {
                    k: finite(r[k]) for k in ("nsd1_vox", "nsd2_vox", "nsd1_mm", "nsd2_mm") if k in r}
    return out


def coverage_report(cells: list) -> list:
    """Rows of (source, species, dataset, method, n per status) for partial-data reporting."""
    agg = defaultdict(lambda: defaultdict(int))
    for c in cells:
        agg[(c["source"], c["species"], c["dataset"], c["method"])][c["status"]] += 1
    rows = []
    for k, st in sorted(agg.items()):
        n_app = sum(v for s, v in st.items() if s != "skipped_by_design")
        att = st["ok"] + sum(st[s] for s in FAILED)
        rows.append(dict(source=k[0], species=k[1], dataset=k[2], method=k[3], n_cells=sum(st.values()),
                         n_applicable=n_app, n_attempted=att, **{f"n_{s}": st[s] for s in STATUSES},
                         coverage=att / n_app if n_app else float("nan")))
    return rows


# ------------------------------------------------------------------ statistics
def rng(seed: int = SEED):
    return np.random.default_rng(seed)


def describe(v, nboot: int = 2000, seed: int = SEED) -> dict:
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if not len(v):
        return dict(n=0, median=np.nan, q1=np.nan, q3=np.nan, mean=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    lo = hi = np.nan
    if len(v) >= 3 and nboot:
        idx = rng(seed).integers(0, len(v), (nboot, len(v)))
        bm = v[idx].mean(1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
    return dict(n=len(v), median=med, q1=q1, q3=q3, mean=v.mean(), ci_lo=lo, ci_hi=hi)


def stratified_boot_ci(groups: list, nboot: int = 2000, seed: int = SEED) -> tuple:
    """Dataset-balanced mean (mean of stratum means) with a stratified bootstrap 95% CI."""
    groups = [np.asarray([x for x in g if math.isfinite(x)], float) for g in groups]
    groups = [g for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan
    est = float(np.mean([g.mean() for g in groups]))
    if nboot == 0 or sum(len(g) for g in groups) < 3:
        return est, np.nan, np.nan
    r = rng(seed)
    bs = np.zeros(nboot)
    for g in groups:
        bs += g[r.integers(0, len(g), (nboot, len(g)))].mean(1)
    bs /= len(groups)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


def holm(ps) -> np.ndarray:
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def cliffs(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def wilcoxon_safe(a, b) -> tuple:
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    if not len(d) or np.allclose(d, 0):
        return 0.0, 1.0
    try:
        r = wilcoxon(a, b)
        return float(r.statistic), float(r.pvalue)
    except ValueError:
        return 0.0, 1.0


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not math.isfinite(v) else f"{float(v):.6g}"
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def write_csv(path: Path, rows: list, cols: list | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in cols})
    print(f"wrote {path} ({len(rows)} rows)")


def read_csv(path: Path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ priors
def code_prior(text: str) -> tuple[str, int]:
    """Mechanical coding of an extraction.csv prior field -> (yes|no|partial|na|unknown, verified)."""
    t = (text or "").strip()
    verified = 1
    if t.upper().startswith("UNVERIFIED:"):
        verified = 0
        t = t.split(":", 1)[1].strip()
    tl = t.lower()
    for code in ("yes", "no", "partial"):
        if re.match(rf"^{code}\b", tl):
            return code, verified
    if tl.startswith("n/a"):
        return "na", verified
    return "unknown", verified


POSE_HARD = re.compile(r"regist|reorient|re-orient|conform|must|require|standard orientation|standard space|"
                       r"template|atlas|aligned|orientation helper|expects", re.I)


def pose_strength(text: str) -> int | None:
    """0 = no pose prior, 1 = soft (augmentation-limited / slice-wise only), 2 = hard (registration,
    mandatory reorientation/conforming, template/atlas alignment). None = unknown."""
    code, _ = code_prior(text)
    if code == "no":
        return 0
    if code == "partial":
        return 1
    if code != "yes":
        return None
    return 2 if POSE_HARD.search(text or "") else 1


def load_priors() -> dict:
    """{method: coded priors} joining method_crosswalk.csv with review/extraction.csv."""
    ext = {r["catalog_id"]: r for r in read_csv(EXTRACTION)} if EXTRACTION.exists() else {}
    out = {}
    for r in read_csv(CROSSWALK):
        e = ext.get(r["extraction_catalog_id"], {})
        fam = r["family_override"] or e.get("family", "")
        fam = fam.replace("UNVERIFIED:", "").strip().split(";")[0].split(" ")[0] or "unknown"
        rec = dict(method=r["method"], catalog_id=r["extraction_catalog_id"], extraction_method=e.get("method", ""),
                   family=fam)
        for k in ("intensity", "shape", "pose_orientation", "brain_size", "contrast_modality"):
            c, v = code_prior(e.get(f"prior_{k}", ""))
            rec[f"{k}_prior"] = c
            rec[f"{k}_verified"] = v
        rec["pose_strength"] = pose_strength(e.get("prior_pose_orientation", ""))
        rec["training_species_text"] = e.get("species_trained", "")
        out[r["method"]] = rec
    return out


def pairs(xs):
    return itertools.combinations(xs, 2)
