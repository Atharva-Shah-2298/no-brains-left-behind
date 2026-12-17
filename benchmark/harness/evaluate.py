"""Array-task entry point: run ONE (method, subject) through the full orientation battery.

This is a thin, robust CLI wrapper around :mod:`run_method`. The scoring logic (48 axis
orientations + N SO(3) rotations, per-cell timeout guarding, back-mapping predicted masks
into canonical space, and long-format CSV emission) already lives in
``run_method.evaluate_subject``; this module reuses it verbatim so there is a single source
of truth for the battery, and adds:

* a ``--resume`` guard that skips a cell whose output CSV already exists and is complete
  (header + one row per expected orientation, so partial / crashed CSVs are re-run), and
* an atomic write (temp file + rename) so a killed job never leaves a half-written CSV that
  a later ``--resume`` would mistake for complete.

One invocation == one SLURM array task == one row-group in ``M/results/raw/``.

Usage
-----
python evaluate.py --method fsl_bet --wrapper ../methods/run_fsl_bet.sh \
    --image sub-01_T1w.nii.gz --gt sub-01_mask.nii.gz \
    --species macaque --gt-tier manual --out ../results/raw/fsl_bet__macaque__sub-01.csv \
    --so3 24 --seed 12345 [--timeout 1800] [--gpu] [--resume] [--no-resume]
"""
# metrics/orient/run_method are sibling modules (harness/ is on sys.path at run time);
# nibabel's load is under-typed, so silence those static-only false positives.
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path
from typing import List

# Ensure the harness directory is importable regardless of the caller's cwd.
_HARNESS_DIR = Path(__file__).resolve().parent
if str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))

import run_method  # noqa: E402  (path set above)


def expected_orientation_count(so3: int) -> int:
    """Number of rows a complete per-cell CSV must contain.

    48 axis orientations plus ``so3`` SO(3) rotations plus 1 SO(3) identity (index 0).

    Parameters
    ----------
    so3 : int
        Number of non-identity SO(3) rotations requested (``--so3``).

    Returns
    -------
    int
        Total expected orientation rows for one (method, subject) cell.
    """
    return 48 + so3 + 1


def csv_is_complete(path: Path, expected_rows: int) -> bool:
    """Return True if ``path`` is a readable CSV with exactly ``expected_rows`` data rows.

    A cell is only skipped on resume when its CSV is present AND has the full complement of
    orientation rows, so an interrupted or truncated run is always recomputed rather than
    silently accepted.

    Parameters
    ----------
    path : Path
        Candidate per-cell CSV.
    expected_rows : int
        Row count from :func:`expected_orientation_count`.

    Returns
    -------
    bool
        True only if the file parses and its row count matches ``expected_rows``.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "orientation" not in reader.fieldnames:
                return False
            rows = sum(1 for _ in reader)
    except (OSError, csv.Error):
        return False
    return rows == expected_rows


def write_rows(out_path: Path, rows: List[dict]) -> None:
    """Atomically write result rows to ``out_path`` as a long-format CSV.

    The rows are written to a temp file in the same directory and then renamed, so a job
    killed mid-write never leaves a partial CSV that resume logic would treat as complete.

    Parameters
    ----------
    out_path : Path
        Destination CSV path (parent directories are created).
    rows : list of dict
        Per-orientation result rows from ``run_method.evaluate_subject``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=out_path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, out_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser (kept separate so it is importable for tests)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--wrapper", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--gt-tier", default="unknown", dest="gt_tier")
    parser.add_argument("--out", required=True)
    parser.add_argument("--so3", type=int, default=24)
    parser.add_argument("--max-axis", type=int, default=0, dest="max_axis",
                        help="Cap axis battery to first N (0=all 48); dry-run only.")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--gpu", action="store_true")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Skip if the out CSV already exists and is complete (default).",
    )
    resume.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Always recompute even if a complete CSV exists.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_path = Path(args.out)
    expected = expected_orientation_count(args.so3)

    if args.resume and csv_is_complete(out_path, expected):
        print(
            f"[resume] {args.method} {args.species} {Path(args.image).name}: "
            f"complete CSV with {expected} rows already at {out_path} -> skip"
        )
        return

    # Reuse the single source of truth for the battery. run_method.evaluate_subject reads
    # the same argparse.Namespace fields (method, wrapper, image, gt, species, gt_tier,
    # so3, seed, timeout, gpu) that this parser produces.
    rows = run_method.evaluate_subject(args)
    write_rows(out_path, rows)

    ok = sum(1 for row in rows if row.get("ok") == 1.0)
    print(
        f"{args.method} {args.species} {Path(args.image).name}: "
        f"{ok}/{len(rows)} orientations succeeded -> {out_path}"
    )


if __name__ == "__main__":
    main()
