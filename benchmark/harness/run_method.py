"""Run one extractor on one subject across the orientation battery and score it.

For a (method, subject) pair this reorients the input through the 48 axis orientations and
a set of SO(3) rotations, calls the method's unified wrapper on each variant, maps the
predicted mask back to canonical space, scores it against ground truth, and writes one
long-format CSV (one row per orientation).

Usage
-----
python run_method.py --method fsl_bet --wrapper ../methods/run_fsl_bet.sh \
    --image sub-01_T1w.nii.gz --gt sub-01_mask.nii.gz \
    --species macaque --gt-tier manual --out results/fsl_bet__sub-01.csv \
    --so3 24 --seed 12345 [--timeout 1200] [--gpu] \
    [--save-mask [DIR] --dataset NFBS --subject NFBS_A00028185]
"""
# metrics/orient are sibling modules (harness/ is on sys.path at run time); nibabel's load
# is under-typed, so silence those static-only false positives.
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import nibabel as nib
import numpy as np

import metrics
import orient


# Per-cell memory cap (PROTOCOL §10, 2026-12-12): the reference workstation (grg1) has 125 GB RAM, so a
# method run whose process tree exceeds 120 GB proportional set size could not run there. Enforced here, in
# the code path every machine uses, so the outcome no longer depends on node size or on co-tenant cells.
MEM_CAP_GB = float(os.environ.get("BEX_MEM_CAP_GB", "120"))
MEM_POLL_S = 5.0


class MemoryCapExceeded(Exception):
    pass


def _tree_pids(root: int) -> List[int]:
    """root's process tree: descendants by parent pid, plus members of root's session (orphans re-parented
    away from the tree when an intermediate process exits)."""
    ppid: Dict[int, int] = {}
    sess: Dict[int, int] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as fh:
                f = fh.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        ppid[int(d)], sess[int(d)] = int(f[1]), int(f[3])
    kids: Dict[int, List[int]] = {}
    for p, pp in ppid.items():
        kids.setdefault(pp, []).append(p)
    out, stack = {root}, [root]
    while stack:
        for k in kids.get(stack.pop(), ()):
            if k not in out:
                out.add(k)
                stack.append(k)
    out.update(p for p, s in sess.items() if s == root)
    return sorted(out)


def _pss_gb(pids: List[int]) -> float:
    """Summed proportional set size (shared pages split among sharers, so forked workers are not
    double-counted); falls back to RSS where smaps_rollup is unavailable."""
    kb = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/smaps_rollup") as fh:
                kb += next(int(l.split()[1]) for l in fh if l.startswith("Pss:"))
        except (OSError, StopIteration):
            try:
                with open(f"/proc/{p}/status") as fh:
                    kb += next((int(l.split()[1]) for l in fh if l.startswith("VmRSS:")), 0)
            except OSError:
                pass
    return kb / 1024 ** 2


def run_group(cmd: List[str], env: Dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    """subprocess.run in its own session; on timeout or when the process tree exceeds MEM_CAP_GB, SIGKILL the
    whole tree so the tool's children (python, singularity, ANTs, ...) cannot outlive the wrapper as orphans."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env, start_new_session=True)
    deadline = time.time() + timeout
    peak = 0.0
    while True:
        try:
            out, err = proc.communicate(timeout=max(0.0, min(MEM_POLL_S, deadline - time.time())))
            return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            pids = _tree_pids(proc.pid)
            peak = max(peak, _pss_gb(pids))
            over, timed_out = peak > MEM_CAP_GB, time.time() >= deadline
            if not (over or timed_out):
                continue
            for p in pids:   # the group first (one call), then stragglers outside it
                try:
                    os.killpg(proc.pid, signal.SIGKILL) if p == proc.pid else os.kill(p, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            out, err = proc.communicate()
            if over:
                raise MemoryCapExceeded(f"memory_cap: process tree PSS {peak:.1f} GB > {MEM_CAP_GB:g} GB")
            raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err) from None


def _run_wrapper(
    wrapper: Path, in_path: Path, out_path: Path, gpu: bool, timeout: int, species: str
) -> Dict[str, float | str]:
    """Call a method wrapper; return status dict (ok, seconds, error).

    The species is exported as BEX_SPECIES so species-sensitive wrappers
    (bet4animal preset, BEN weights, ants/atlasbrex template) can pick the
    correct per-species configuration instead of a hardcoded default.
    """
    cmd = ["bash", str(wrapper), str(in_path), str(out_path)]
    if gpu:
        cmd.append("--gpu")
    env = dict(os.environ, BEX_SPECIES=species)
    start = time.time()
    try:
        proc = run_group(cmd, env, timeout)
        seconds = time.time() - start
        if proc.returncode != 0 or not out_path.exists():
            err = proc.stderr[-500:]
            # A method that emits an all-background mask makes a wrapper's
            # keep-largest-connected-component step run argmax on an empty
            # sequence. That is a legitimate empty prediction (scored dice=0
            # downstream), not a harness fault, so record it cleanly instead
            # of dumping the traceback into every such row.
            if "argmax of an empty sequence" in err or "attempt to get argmax" in err:
                err = "empty_prediction"
            return {"ok": 0.0, "seconds": seconds, "error": err}
        return {"ok": 1.0, "seconds": seconds, "error": ""}
    except subprocess.TimeoutExpired:
        return {"ok": 0.0, "seconds": float(timeout), "error": "timeout"}
    except MemoryCapExceeded as e:
        return {"ok": 0.0, "seconds": time.time() - start, "error": str(e)}


def _vol3d(arr: np.ndarray) -> np.ndarray:
    """Drop trailing singleton axes (e.g. masks stored as X×Y×Z×1); a real 4D volume is an error."""
    if arr.ndim > 3:
        if any(s != 1 for s in arr.shape[3:]):
            raise ValueError(f"expected a 3D volume, got shape {arr.shape}")
        arr = arr.reshape(arr.shape[:3])
    return arr


def _score_row(
    pred_canonical: np.ndarray, gt: np.ndarray, spacing) -> Dict[str, float]:
    return metrics.all_metrics(pred_canonical, gt, spacing)


def to_standard(img, gt: np.ndarray, gt_zooms, standard: str):
    """PROTOCOL §3 standard orientation. 'ras': reorient image and GT array with the SAME exact
    axis permutation/flip (closest RAS frame of the image affine; no resampling) and permute the GT
    zooms to match. 'native': the image as distributed (v1 behaviour).
    Returns (img_std, gt_std, spacing_std, back) with back(mask_std) -> mask on the input grid."""
    zooms = np.asarray([float(z) for z in gt_zooms[:3]])
    if standard == "native":
        return img, gt, tuple(zooms), (lambda m: m)
    ornt = nib.orientations.io_orientation(img.affine)
    if np.array_equal(ornt, nib.orientations.axcodes2ornt(("R", "A", "S"))):
        return img, gt, tuple(zooms), (lambda m: m)
    back_ornt = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R", "A", "S")), ornt)
    spacing = np.empty(3)
    spacing[ornt[:, 0].astype(int)] = zooms
    return (img.as_reoriented(ornt), nib.orientations.apply_orientation(gt, ornt),
            tuple(float(z) for z in spacing),
            lambda m: nib.orientations.apply_orientation(m, back_ornt))


def evaluate_subject(args: argparse.Namespace) -> List[Dict[str, object]]:
    """Run the full orientation battery for one (method, subject) and return result rows."""
    img_in = nib.load(args.image)
    gt_img = nib.load(args.gt)
    standard = getattr(args, "standard", "native")
    img, gt, spacing, to_input = to_standard(
        img_in, _vol3d(np.asanyarray(gt_img.dataobj)) > 0.5, gt_img.header.get_zooms(), standard)
    rows: List[Dict[str, object]] = []
    wrapper = Path(args.wrapper)
    subject = Path(args.image).name.split(".")[0]
    mask_dir = None
    mask_name = getattr(args, "subject", "") or subject
    if getattr(args, "save_mask", None):
        mask_dir = (Path(args.save_mask).expanduser() / args.species
                    / (getattr(args, "dataset", "") or "unknown") / args.method)
        mask_dir.mkdir(parents=True, exist_ok=True)

    def save_mask(pred_std: np.ndarray, label: str) -> None:
        """Keep the predicted mask in INPUT space (the input file's own grid and affine), uint8
        NIfTI. The standard (identity) orientation gets no suffix; every other variant
        is <subject>__<orientation>.nii.gz."""
        name = mask_name if label == "axis_00" else f"{mask_name}__{label}"
        hdr = img_in.header.copy()
        hdr.set_data_dtype(np.uint8)
        hdr.set_slope_inter(1, 0)
        nib.save(nib.Nifti1Image(to_input(pred_std).astype(np.uint8), img_in.affine, hdr),
                 mask_dir / f"{name}.nii.gz")

    def one(battery: str, label: str, variant_img, inverse) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "in.nii.gz"
            out_path = Path(td) / "mask.nii.gz"
            nib.save(variant_img, in_path)
            status = _run_wrapper(
                wrapper, in_path, out_path, args.gpu, args.timeout, args.species
            )
            row: Dict[str, object] = {
                "method": args.method, "species": args.species,
                "gt_tier": args.gt_tier, "subject": subject,
                "battery": battery, "orientation": label,
                "ok": status["ok"], "seconds": status["seconds"],
                "error": status["error"], "standard": standard,
            }
            if status["ok"] == 1.0:
                pred = _vol3d(np.asanyarray(nib.load(out_path).dataobj)) > 0.5
                pred_canonical = inverse(pred)
                row.update(_score_row(pred_canonical, gt, spacing))
                if mask_dir is not None:
                    save_mask(pred_canonical, label)
            else:
                row.update({"dice": 0.0, "jaccard": 0.0, "hd95_mm": float("inf")})
            rows.append(row)

    # Battery A: 48 exact axis orientations (idx 0 is the canonical identity).
    # --max-axis caps the count for fast dry-runs; default (0) runs all 48.
    # --axis-set proper keeps the 24 proper rotations (det +1); labels keep the 48-list index.
    max_axis = getattr(args, "max_axis", 0) or 0
    proper_only = getattr(args, "axis_set", "all") == "proper"
    # --only-orientations runs a subset of the battery labels (Slurm spreads one cell's orientations
    # over tasks and merges the per-orientation CSVs; rows are identical to a full run's rows)
    only = set(filter(None, (getattr(args, "only_orientations", "") or "").split(",")))
    for idx, ornt in enumerate(orient.all_axis_orientations()):
        if max_axis and idx >= max_axis:
            break
        if proper_only and not orient.is_proper(ornt):
            continue
        if only and f"axis_{idx:02d}" not in only:
            continue
        v_img, inv = orient.reorient_axis(img, ornt)
        one("axis48", f"axis_{idx:02d}", v_img, inv)

    # Battery B: SO(3) rotations (idx 0 is the identity = canonical reference).
    # --so3 -1 skips it entirely (canonical run = the single axis_00 row).
    if args.so3 >= 0:
        for angle, rot in orient.sampled_so3_rotations(seed=args.seed, n=args.so3):
            if only and f"so3_{angle:05.1f}deg" not in only:
                continue
            v_img, inv = orient.reorient_so3(img, rot, order=1)
            one("so3", f"so3_{angle:05.1f}deg", v_img, inv)

    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True)
    p.add_argument("--wrapper", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--species", required=True)
    p.add_argument("--gt-tier", default="unknown", dest="gt_tier")
    p.add_argument("--out", required=True)
    p.add_argument("--so3", type=int, default=24,
                   help="SO(3) samples besides the identity; 0 = identity only, -1 = no SO(3) rows")
    p.add_argument("--max-axis", type=int, default=0, dest="max_axis",
                   help="Cap the axis battery to the first N orientations (0 = all 48). "
                        "For fast dry-runs only.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--save-mask", nargs="?", const="~/bex_results/masks", default=None,
                   dest="save_mask", metavar="DIR",
                   help="Keep each predicted mask (input space, uint8) at "
                        "DIR/<species>/<dataset>/<method>/<subject>[__<orientation>].nii.gz "
                        "(DIR default ~/bex_results/masks). Off when absent.")
    p.add_argument("--dataset", default="",
                   help="Dataset name used in the --save-mask path.")
    p.add_argument("--subject", default="",
                   help="Subject id for the --save-mask file name (default: image file stem; "
                        "the CSV 'subject' column is always the image file stem).")
    p.add_argument("--axis-set", choices=["all", "proper"], default="all", dest="axis_set",
                   help="axis battery: all 48 signed permutations, or the 24 proper rotations "
                        "(det +1; PROTOCOL §3 deviation 2026-12-10)")
    p.add_argument("--only-orientations", default="", dest="only_orientations",
                   help="comma list of orientation labels (e.g. axis_05,so3_087.3deg) to run from the "
                        "battery selected by --axis-set/--so3; default all")
    p.add_argument("--standard", choices=["native", "ras"], default="native",
                   help="Standard (identity) orientation: 'ras' = closest-RAS reorientation of the "
                        "input (PROTOCOL §3, exact, no resampling; GT reoriented identically, mask "
                        "saved back on the input grid); 'native' = as distributed (v1 behaviour).")
    args = p.parse_args()

    rows = evaluate_subject(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(1 for r in rows if r["ok"] == 1.0)
    print(f"{args.method} {args.species} {Path(args.image).name}: "
          f"{ok}/{len(rows)} orientations succeeded -> {out}")


if __name__ == "__main__":
    main()
