"""Parallel (method x subject) sweep runner for the grg1 human brain-extraction benchmark.

Single-workstation replacement for the BR200 sbatch array. Reads the human manifest,
runs each (method, subject) cell through run_method.py, and writes one raw CSV per cell
to results/raw/<method>__<subject>.csv. Resume-safe (skips cells whose CSV already has
the expected row count). GPU methods share a small semaphore so the single A6000 is not
oversubscribed; CPU methods fill the remaining worker slots.

Usage
-----
python run_sweep.py --mode canonical --methods fsl_bet,bet2,deepbet,hdbet \
    --jobs 10 --gpu-jobs 3 [--datasets NFBS,LPBA40] [--limit-per-dataset N]
python run_sweep.py --mode battery  --so3 24 --jobs 8 --gpu-jobs 2

Options added for the cross-species arm (defaults keep the human sweep unchanged):
  --manifest TSV      read subjects from any manifest (gt_path or mask_path column; species
                      column honoured, default human)
  --save-mask [DIR]   keep predicted masks in input space under
                      DIR/<species>/<dataset>/<method>/<subject>[__<orientation>].nii.gz
                      (DIR default ~/bex_results/masks)
  --registry grg1     use registry_grg1.REGISTRY (all species): non-applicable cells are listed
                      in <raw-dir>/_skipped_by_design.tsv, raw CSVs are
                      <method>__<dataset>__<subject>.csv under ~/bex_results/raw_grg1/<mode>/
  --raw-dir DIR       override the raw CSV directory
"""
from __future__ import annotations
import argparse, csv, os, subprocess, sys, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

HARNESS = Path(__file__).resolve().parent
BENCH = HARNESS.parent
METHODS_DIR = BENCH / "methods_grg1"
RESULTS_RAW = BENCH / "results" / "raw"
MANIFEST = BENCH / "results" / "human_subjects.tsv"
HARNESS_PY = "/home/athshah/miniconda3/envs/bex-harness/bin/python"

# method -> (gpu?, per-cell timeout seconds). wrapper is methods_grg1/run_<name>.sh
REGISTRY = {
    # classical / CPU
    "fsl_bet":      dict(gpu=False, timeout=300),
    "bet2":         dict(gpu=False, timeout=400),
    "fs_watershed": dict(gpu=False, timeout=600),
    "robex":        dict(gpu=False, timeout=600),
    "ants":         dict(gpu=False, timeout=2400),
    "afni_3dskullstrip": dict(gpu=False, timeout=900),
    "evac":         dict(gpu=False, timeout=600),   # dipy TF, CPU
    # DL / GPU
    "synthstrip":   dict(gpu=True,  timeout=600),
    "deepbet":      dict(gpu=True,  timeout=600),
    "hdbet":        dict(gpu=True,  timeout=900),
    "brainchop":    dict(gpu=True,  timeout=600),
    "brainmage":    dict(gpu=True,  timeout=900),
    "fastsurfer":   dict(gpu=True,  timeout=1200),
    "ben":          dict(gpu=True,  timeout=900),
    "pumba":        dict(gpu=True,  timeout=900),
    "deepbrain":    dict(gpu=True,  timeout=900),
}


def expected_rows(mode: str, so3: int, canonical_rows: int = 2, axis_set: str = "all") -> int:
    if mode == "canonical":
        # 2 = axis_00 + SO(3) identity (v1 layout); 1 = axis_00 only
        return canonical_rows
    # axis battery (48, or 24 proper rotations) + so3 samples (the SO(3) identity row is extra)
    return (24 if axis_set == "proper" else 48) + max(so3, 0)


def cell_done(out: Path, need: int) -> bool:
    if not out.exists():
        return False
    try:
        with out.open() as fh:
            n = sum(1 for _ in fh) - 1  # minus header
        return n >= need
    except Exception:
        return False


def load_manifest(datasets, limit, modalities=None, manifest=MANIFEST):
    rows = []
    with Path(manifest).open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if datasets and r["dataset"] not in datasets:
                continue
            if modalities and r.get("modality", "T1w") not in modalities:
                continue
            # shared ~/bex_data layout names the GT column mask_path; human_subjects.tsv gt_path
            r.setdefault("gt_path", r.get("mask_path", ""))
            r["species"] = r.get("species") or "human"
            rows.append(r)
    if limit:
        # cap subjects per dataset (deterministic: first N by subject_id)
        from collections import defaultdict
        byds = defaultdict(list)
        for r in sorted(rows, key=lambda x: x["subject_id"]):
            byds[r["dataset"]].append(r)
        rows = [r for ds in byds.values() for r in ds[:limit]]
    return rows


def cell_command(m: str, s: dict, out: Path, reg: dict, mode: str, so3: int,
                 save_mask: str | None = None, canonical_rows: int = 2,
                 standard: str = "native", axis_set: str = "all") -> tuple[list, int]:
    """run_method.py argv and outer wall-clock guard for one (method, subject) cell.
    Shared by main() below and benchmark/sweep/scheduler.py."""
    cmd = [HARNESS_PY, str(HARNESS / "run_method.py"),
           "--method", m, "--wrapper", str(METHODS_DIR / f"run_{m}.sh"),
           "--image", s["image_path"], "--gt", s["gt_path"],
           "--species", s["species"], "--gt-tier", s["gt_tier"],
           "--out", str(out), "--timeout", str(reg["timeout"])]
    if save_mask:
        cmd += ["--save-mask", save_mask, "--dataset", s["dataset"],
                "--subject", s["subject_id"]]
    if mode == "canonical":
        cmd += ["--max-axis", "1", "--so3", "0" if canonical_rows == 2 else "-1"]
    else:
        cmd += ["--so3", str(so3)]
        if axis_set != "all":
            cmd += ["--axis-set", axis_set]
    if reg["gpu"]:
        cmd += ["--gpu"]
    if standard != "native":
        cmd += ["--standard", standard]
    # outer guard = per-cell timeout * (n orientations) + slack
    return cmd, reg["timeout"] * expected_rows(mode, so3, canonical_rows, axis_set) + 120


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["canonical", "battery"], default="canonical")
    p.add_argument("--so3", type=int, default=24, help="SO(3) samples in battery mode")
    p.add_argument("--methods", default="",
                   help="comma list of method names (default: all registered)")
    p.add_argument("--registry", choices=["human", "grg1"], default="human",
                   help="human = REGISTRY above (frozen human sweep); grg1 = "
                        "registry_grg1.REGISTRY (all species, applicability + presets)")
    p.add_argument("--manifest", default=str(MANIFEST),
                   help="subjects TSV (columns subject_id, dataset, image_path, gt_path or "
                        "mask_path, gt_tier, [species, modality])")
    p.add_argument("--raw-dir", default="", dest="raw_dir",
                   help="override the raw CSV directory")
    p.add_argument("--save-mask", nargs="?", const="~/bex_results/masks", default=None,
                   dest="save_mask", metavar="DIR",
                   help="keep predicted masks (input space) under "
                        "DIR/<species>/<dataset>/<method>/<subject>[__<orientation>].nii.gz")
    p.add_argument("--datasets", default="", help="comma list to restrict datasets")
    p.add_argument("--modalities", default="", help="comma list to restrict modality (e.g. T1w)")
    p.add_argument("--limit-per-dataset", type=int, default=0, dest="limit")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--gpu-jobs", type=int, default=3)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--canonical-rows", type=int, choices=[1, 2], default=2, dest="canonical_rows",
                   help="canonical mode: 2 = axis_00 + SO(3) identity (v1 layout), 1 = axis_00 only")
    p.add_argument("--standard", choices=["native", "ras"], default="native",
                   help="identity orientation: native = as distributed (v1), ras = closest RAS "
                        "(PROTOCOL §3)")
    args = p.parse_args()

    registry = REGISTRY
    applicable = None
    if args.registry == "grg1":
        import registry_grg1
        registry, applicable = registry_grg1.REGISTRY, registry_grg1.applicable
    methods = [m.strip() for m in (args.methods or ",".join(registry)).split(",") if m.strip()]
    if args.registry == "grg1":
        methods = [registry_grg1.ALIASES.get(m, m) for m in methods]
    unknown = [m for m in methods if m not in registry]
    if unknown:
        sys.exit(f"unknown methods: {unknown}")
    datasets = set(d.strip() for d in args.datasets.split(",") if d.strip())
    modalities = set(m.strip() for m in args.modalities.split(",") if m.strip())
    subjects = load_manifest(datasets, args.limit, modalities, args.manifest)
    need = expected_rows(args.mode, args.so3, args.canonical_rows)
    # battery results go to a separate dir so they never overwrite the 2-row canonical CSVs
    if args.raw_dir:
        raw_dir = Path(args.raw_dir).expanduser()
    elif args.registry == "grg1":
        raw_dir = Path("~/bex_results/raw_grg1").expanduser() / args.mode
    else:
        raw_dir = RESULTS_RAW if args.mode == "canonical" else (BENCH / "results" / "raw_battery")
    raw_dir.mkdir(parents=True, exist_ok=True)

    valid_methods = []
    for m in methods:
        if (METHODS_DIR / f"run_{m}.sh").exists():
            valid_methods.append(m)
        else:
            print(f"[skip] no wrapper for {m}: {METHODS_DIR / f'run_{m}.sh'}")
    # subject-major ordering so GPU and CPU methods interleave (keeps the GPU
    # busy on DL cells while CPU workers handle classical cells concurrently,
    # instead of draining every CPU method before any GPU method starts).
    cells, skipped = [], []
    for s in subjects:
        for m in valid_methods:
            if applicable is not None:
                run, domain, reason = applicable(m, s["species"])
                if not run:
                    skipped.append((m, s, reason))
                    continue
                # subject ids repeat across datasets/species in the shared layout
                out = raw_dir / f"{m}__{s['dataset']}__{s['subject_id']}.csv"
            else:
                out = raw_dir / f"{m}__{s['subject_id']}.csv"
            if cell_done(out, need):
                continue
            cells.append((m, s, out))
    if skipped:
        with (raw_dir / "_skipped_by_design.tsv").open("w") as fh:
            fh.write("method\tspecies\tdataset\tsubject_id\tstatus\treason\n")
            for m, s, reason in skipped:
                fh.write(f"{m}\t{s['species']}\t{s['dataset']}\t{s['subject_id']}\t"
                         f"skipped_by_design\t{reason}\n")
        print(f"skipped_by_design cells: {len(skipped)} -> {raw_dir / '_skipped_by_design.tsv'}")

    total_possible = len(methods) * len(subjects) - len(skipped)
    print(f"methods={len(methods)} subjects={len(subjects)} "
          f"total_cells={total_possible} pending={len(cells)} "
          f"(resume skipped {total_possible - len(cells)}) mode={args.mode} need_rows={need}")
    if args.dry_run or not cells:
        return

    gpu_sema = threading.Semaphore(args.gpu_jobs)
    counter = {"done": 0, "fail": 0}
    lock = threading.Lock()
    t0 = time.time()

    def run_cell(cell):
        m, s, out = cell
        reg = registry[m]
        cmd, outer = cell_command(m, s, out, reg, args.mode, args.so3, args.save_mask,
                                  args.canonical_rows, args.standard)
        sema = gpu_sema if reg["gpu"] else None
        if sema: sema.acquire()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=outer)
            ok = r.returncode == 0 and cell_done(out, need)
        except subprocess.TimeoutExpired:
            ok = False
        finally:
            if sema: sema.release()
        with lock:
            counter["done" if ok else "fail"] += 1
            n = counter["done"] + counter["fail"]
            if n % 25 == 0 or n == len(cells):
                el = time.time() - t0
                rate = n / el if el else 0
                eta = (len(cells) - n) / rate / 60 if rate else 0
                print(f"  [{n}/{len(cells)}] ok={counter['done']} fail={counter['fail']} "
                      f"{rate:.2f} cells/s ETA {eta:.0f} min", flush=True)
        return ok

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(run_cell, cells))
    print(f"DONE ok={counter['done']} fail={counter['fail']} "
          f"elapsed {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
