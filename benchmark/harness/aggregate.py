"""Aggregate per-cell orientation-battery CSVs into robustness metrics + statistics.

Reads every per-cell long CSV under ``M/results/raw/`` (one file per (method, subject),
one row per orientation, schema emitted by ``run_method`` / ``evaluate``), and produces two
tidy outputs under ``M/results/``:

* ``aggregate.csv``      -- one row per (method, species, gt_tier, subject): the canonical /
  mean / worst orientation Dice, orientation_drop, success_rate, and angle_at_half_failure
  for that subject.
* ``summary.csv``        -- one row per (method, species, gt_tier): those robustness metrics
  reduced across subjects (mean + bootstrap 95% CI), the paired Wilcoxon
  canonical-vs-worst p-value, subject count ``n``, and an ``underpowered`` flag.

It also writes, when scipy / scikit-posthocs are importable:

* ``friedman.csv``       -- per (species, gt_tier): Friedman statistic + p across methods
  (skipped and flagged underpowered when n < MIN_SUBJECTS).
* ``nemenyi.csv``        -- per (species, gt_tier): long-format pairwise Nemenyi p-values
  from the post-hoc test following a significant Friedman.

Rigor rules enforced (from the audit):
  (a) MIN-N: a species/tier with < MIN_SUBJECTS subjects is never fed to Friedman/Nemenyi;
      those cells are flagged ``underpowered=True`` and the omnibus test is skipped.
  (b) NHP Tier-2 CIRCULARITY GUARD: when a U-Net-family (DL) method is scored against the
      NHP-BrainExtraction semi masks, only the hand-edited subset of subjects is kept, and
      the surviving rows are marked ``circularity_guard=hand_edited_subset``.
  (c) GT tiers are never mixed inside a single headline number: every grouping key carries
      ``gt_tier`` and all reductions are within (method, species, gt_tier).

Usage
-----
python aggregate.py [--raw M/results/raw] [--out-dir M/results] \
    [--min-subjects 8] [--success-dice 0.90] [--half-fail-dice 0.50] \
    [--nhp-hand-edited-file hand_edited_subjects.txt] [--n-boot 2000] [--seed 12345]
"""
# pyright: reportMissingImports=false
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except Exception:  # noqa: BLE001
    scipy_stats = None  # statistics degrade gracefully if scipy is unavailable

try:
    import scikit_posthocs as sp
except Exception:  # noqa: BLE001
    sp = None  # Nemenyi skipped (and reported) if scikit-posthocs is unavailable


# --- Configuration -----------------------------------------------------------------------

#: Method-name substrings (lowercased) that identify U-Net / deep-learning family methods.
#: Used only by the NHP Tier-2 circularity guard. Matching is substring, case-insensitive.
DL_FAMILY_MARKERS: Tuple[str, ...] = (
    "ben",
    "nhp-brainextraction",
    "nhp_brainextraction",
    "nbest",
    "rs2-net",
    "rs2net",
    "mu-net",
    "munet",
    "unet",
    "u-net",
    "synthstrip",
    "pumba",
    "brainchop",
    "mindgrab",
    "deepbrain",
    "deepbet",
    "hd-bet",
    "hdbet",
    "brainmage",
    "evac",
    "fastsurfer",
    "deep-mri",
    "restlu",
    "camri-unet",
    "samson",
)

#: The Tier-2 semi dataset that triggers the circularity guard (lowercased substring match
#: on gt_tier). Only NHP-BrainExtraction semi masks are affected per USABLE_GT_TIERS.md.
NHP_SEMI_TIER_MARKERS: Tuple[str, ...] = ("semi", "tier2", "tier-2", "nhp")


def is_dl_method(method: str) -> bool:
    """Return True if ``method`` is a U-Net / deep-learning family extractor."""
    name = method.lower()
    return any(marker in name for marker in DL_FAMILY_MARKERS)


def is_nhp_semi_tier(species: str, gt_tier: str) -> bool:
    """Return True for macaque NHP-BrainExtraction semi (Tier-2) ground truth."""
    if species.lower() != "macaque":
        return False
    tier = gt_tier.lower()
    return any(marker in tier for marker in NHP_SEMI_TIER_MARKERS)


# --- Loading -----------------------------------------------------------------------------

_NON_RESULTS: List[Dict[str, object]] = []


def load_raw(raw_dir: Path) -> pd.DataFrame:
    """Load and concatenate every per-cell CSV under ``raw_dir``.

    Parameters
    ----------
    raw_dir : Path
        Directory holding one CSV per (method, subject).

    Returns
    -------
    pandas.DataFrame
        Concatenated long-format rows. Empty (0-row) DataFrame if nothing is found.
    """
    paths = sorted(glob.glob(str(raw_dir / "**" / "*.csv"), recursive=True))
    frames: List[pd.DataFrame] = []
    for path in paths:
        try:
            frame = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            continue
        if len(frame) == 0:
            continue
        # Skip non-result cells: if every orientation failed, no mask was ever
        # produced, so the row group is a refusal/crash/timeout, not Dice 0.0.
        # Keep partial-success cells untouched; those did produce real masks.
        if "ok" in frame.columns and "error" in frame.columns:
            ok_num = pd.to_numeric(frame["ok"], errors="coerce").fillna(0.0)
            all_failed = bool((ok_num == 0).all())
            if all_failed:
                # A cell where no orientation produced a mask is a refusal/crash/timeout,
                # NOT "the method tried and scored 0" -> keep it out of the Dice table.
                # But NEVER silently delete it: record it so "attempted, produced nothing"
                # is reported rather than vanishing from the benchmark entirely.
                errs = [str(e) for e in frame["error"] if str(e) not in ("", "nan")]
                blob = " ".join(errs).lower()
                # Categorise MECHANISTICALLY (why no mask was produced), never by how
                # small the Dice was. Using Dice to decide whether a cell counts as a
                # measurement is circular; the honest question is "did the tool answer?".
                if "timeout" in blob or "exceeded" in blob or "wall-clock" in blob:
                    cat = "not_measured_timeout"   # OUR compute limit, not the method's fault
                elif "not found" in blob or "no such" in blob:
                    cat = "infra_missing"          # binary/container/weights absent - never ran
                elif "not applicable" in blob or "trimmed" in blob or "skipped" in blob:
                    cat = "skipped_by_design"      # our guard stopped it before it ran
                else:
                    cat = "cannot_process"         # ran, refused/crashed, emitted no mask
                _NON_RESULTS.append({
                    "source_file": os.path.basename(path),
                    "method": str(frame["method"].iloc[0]) if "method" in frame else "",
                    "species": str(frame["species"].iloc[0]) if "species" in frame else "",
                    "subject": os.path.basename(path).split("__", 1)[1].rsplit(".csv", 1)[0]
                               if "__" in os.path.basename(path) else "",
                    "category": cat,
                    "n_orientations": int(len(frame)),
                    "reason": (errs[0][:200] if errs else "no error text"),
                })
                continue
        base = os.path.basename(path)
        frame["source_file"] = base
        # The per-cell CSV is named ``METHOD__SUBJECT.csv`` and that SUBJECT (from the
        # manifest) is authoritative. The in-CSV ``subject`` column is derived from the
        # image path by evaluate.py and can collapse to a modality token (e.g. every
        # Larsen pig lands on "T1"), which would undercount n_subjects. Override it with
        # the filename-derived id so grouping, n counts, and pairing stay correct.
        if "__" in base:
            frame["subject"] = base.split("__", 1)[1].rsplit(".csv", 1)[0]
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# --- Per-subject robustness metrics ------------------------------------------------------

def _canonical_dice(cell: pd.DataFrame) -> float:
    """Dice at orientation index 0 (identity): axis_00 preferred, else so3 0-degree."""
    axis0 = cell[cell["orientation"] == "axis_00"]
    if len(axis0) > 0:
        return float(axis0["dice"].iloc[0])
    # Fall back to the SO(3) identity row (angle 0.0) if the axis battery is absent.
    so3_id = cell[cell["orientation"].astype(str).str.startswith("so3_00.0")]
    if len(so3_id) > 0:
        return float(so3_id["dice"].iloc[0])
    return float("nan")


def _angle_at_half_failure(
    cell: pd.DataFrame, canonical: float, half_fail_dice: float
) -> float:
    """Smallest SO(3) rotation angle (deg) at which Dice first drops below the threshold.

    Uses the SO(3) battery only (axis flips have no angle). The threshold is
    ``half_fail_dice`` in absolute Dice (default 0.50), read off the monotone-scanned curve
    ordered by angle. Returns NaN if the curve never crosses (robust across all angles) or
    if there is no SO(3) data.

    Parameters
    ----------
    cell : pandas.DataFrame
        Rows for one (method, subject).
    canonical : float
        Canonical Dice (unused for the absolute threshold, retained for clarity/logging).
    half_fail_dice : float
        Absolute Dice threshold defining "half failure".

    Returns
    -------
    float
        Angle in degrees at first sub-threshold crossing, or NaN.
    """
    so3 = cell[cell["battery"] == "so3"].copy()
    if len(so3) == 0:
        return float("nan")
    # Parse the numeric angle out of labels like "so3_045.0deg".
    angles = (
        so3["orientation"].astype(str)
        .str.replace("so3_", "", regex=False)
        .str.replace("deg", "", regex=False)
    )
    so3 = so3.assign(_angle=pd.to_numeric(angles, errors="coerce"))
    so3 = so3.dropna(subset=["_angle"]).sort_values("_angle")
    below = so3[so3["dice"] < half_fail_dice]
    if len(below) == 0:
        return float("nan")
    return float(below["_angle"].iloc[0])


def subject_robustness(cell: pd.DataFrame, success_dice: float, half_fail_dice: float) -> Dict[str, float]:
    """Compute robustness metrics for one (method, subject) cell.

    Parameters
    ----------
    cell : pandas.DataFrame
        All orientation rows for one (method, subject).
    success_dice : float
        Dice threshold for a "successful" orientation (default 0.90).
    half_fail_dice : float
        Dice threshold for angle_at_half_failure (default 0.50).

    Returns
    -------
    dict
        canonical_dice, mean_orientation_dice, worst_orientation_dice, orientation_drop,
        success_rate, angle_at_half_failure, n_orientations.
    """
    dice_vals = pd.to_numeric(cell["dice"], errors="coerce").to_numpy(dtype=float)
    dice_vals = dice_vals[np.isfinite(dice_vals)]
    canonical = _canonical_dice(cell)
    if dice_vals.size == 0:
        return {
            "canonical_dice": canonical,
            "mean_orientation_dice": float("nan"),
            "worst_orientation_dice": float("nan"),
            "orientation_drop": float("nan"),
            "success_rate": float("nan"),
            "angle_at_half_failure": float("nan"),
            "n_orientations": 0,
        }
    mean_dice = float(np.mean(dice_vals))
    worst_dice = float(np.min(dice_vals))
    drop = canonical - worst_dice if np.isfinite(canonical) else float("nan")
    success_rate = float(np.mean(dice_vals >= success_dice))
    return {
        "canonical_dice": canonical,
        "mean_orientation_dice": mean_dice,
        "worst_orientation_dice": worst_dice,
        "orientation_drop": drop,
        "success_rate": success_rate,
        "angle_at_half_failure": _angle_at_half_failure(cell, canonical, half_fail_dice),
        "n_orientations": int(dice_vals.size),
    }


# --- Circularity guard -------------------------------------------------------------------

def load_hand_edited_subset(path: Optional[Path]) -> Optional[Set[str]]:
    """Load the NHP hand-edited subject whitelist (one subject id per line).

    Parameters
    ----------
    path : Path or None
        File of allowed subject ids. If None or missing, returns None (guard cannot
        subset and instead drops the affected cells, erring on the safe side).

    Returns
    -------
    set of str or None
        Allowed subject ids, or None if unavailable.
    """
    if path is None or not Path(path).exists():
        return None
    subjects: Set[str] = set()
    for line in Path(path).read_text().splitlines():
        token = line.strip()
        if token and not token.startswith("#"):
            subjects.add(token)
    return subjects or None


def apply_circularity_guard(
    per_subject: pd.DataFrame, hand_edited: Optional[Set[str]]
) -> pd.DataFrame:
    """Apply the NHP Tier-2 circularity guard to the per-subject table.

    For DL-family methods scored on NHP-BrainExtraction semi masks, keep only the
    hand-edited subset of subjects and stamp ``circularity_guard=hand_edited_subset``. All
    other rows pass through with ``circularity_guard=none``. If no hand-edited whitelist is
    available, the affected DL/NHP-semi rows are DROPPED (conservative: never score a DL
    method on model-generated masks of its own family).

    Parameters
    ----------
    per_subject : pandas.DataFrame
        One row per (method, species, gt_tier, subject) with a ``subject`` column.
    hand_edited : set of str or None
        Whitelist of hand-edited subject ids.

    Returns
    -------
    pandas.DataFrame
        Guarded table with a ``circularity_guard`` column.
    """
    if len(per_subject) == 0:
        out = per_subject.copy()
        out["circularity_guard"] = pd.Series(dtype=object)
        return out

    affected = per_subject.apply(
        lambda r: is_dl_method(str(r["method"]))
        and is_nhp_semi_tier(str(r["species"]), str(r["gt_tier"])),
        axis=1,
    )
    guard = pd.Series(["none"] * len(per_subject), index=per_subject.index, dtype=object)

    if not affected.any():
        out = per_subject.copy()
        out["circularity_guard"] = guard
        return out

    if hand_edited is None:
        # No whitelist: drop the affected cells entirely rather than risk circularity.
        kept = per_subject[~affected].copy()
        kept["circularity_guard"] = "none"
        return kept

    def subj_ok(row: pd.Series) -> bool:
        return str(row["subject"]) in hand_edited

    in_subset = per_subject.apply(subj_ok, axis=1)
    keep_mask = (~affected) | (affected & in_subset)
    out = per_subject[keep_mask].copy()
    stamped = out.index.to_series().map(
        lambda idx: "hand_edited_subset" if bool(affected.loc[idx]) else "none"
    )
    out["circularity_guard"] = stamped.to_numpy()
    return out


# --- Statistics --------------------------------------------------------------------------

def bootstrap_ci(
    values: Sequence[float], n_boot: int, seed: int, alpha: float = 0.05
) -> Tuple[float, float]:
    """Percentile bootstrap 95% CI for the mean of ``values``.

    Parameters
    ----------
    values : sequence of float
        Per-subject metric values (NaNs dropped).
    n_boot : int
        Bootstrap resample count.
    seed : int
        RNG seed (deterministic).
    alpha : float, optional
        Two-sided significance level (default 0.05 -> 95% CI).

    Returns
    -------
    (float, float)
        (lower, upper) CI bounds; (NaN, NaN) if fewer than 2 finite values.
    """
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        means[i] = float(np.mean(sample))
    lower = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return (lower, upper)


def paired_wilcoxon_canonical_vs_worst(cell: pd.DataFrame) -> Tuple[float, float, int]:
    """Paired Wilcoxon signed-rank on canonical vs worst orientation Dice across subjects.

    Parameters
    ----------
    cell : pandas.DataFrame
        Per-subject rows for one (method, species, gt_tier) with ``canonical_dice`` and
        ``worst_orientation_dice`` columns.

    Returns
    -------
    (float, float, int)
        (statistic, p_value, n_pairs). NaNs if scipy is missing, fewer than 2 non-tied
        pairs remain, or all differences are zero.
    """
    if scipy_stats is None:
        return (float("nan"), float("nan"), 0)
    paired = cell[["canonical_dice", "worst_orientation_dice"]].dropna()
    if len(paired) < 2:
        return (float("nan"), float("nan"), len(paired))
    diffs = paired["canonical_dice"].to_numpy() - paired["worst_orientation_dice"].to_numpy()
    if np.allclose(diffs, 0.0):
        return (float("nan"), float("nan"), len(paired))
    try:
        result = scipy_stats.wilcoxon(
            paired["canonical_dice"].to_numpy(),
            paired["worst_orientation_dice"].to_numpy(),
            zero_method="wilcox",
        )
        return (float(result.statistic), float(result.pvalue), len(paired))
    except ValueError:
        return (float("nan"), float("nan"), len(paired))


def _dice_matrix_by_method(
    group: pd.DataFrame, metric: str
) -> Tuple[List[str], np.ndarray]:
    """Build a subjects x methods matrix of ``metric`` on the common subject set.

    Friedman requires the same blocks (subjects) measured under every treatment (method),
    so only subjects present for ALL methods are kept.

    Returns
    -------
    (list of str, np.ndarray)
        Ordered method names and the aligned (n_subjects x n_methods) value matrix.
    """
    wide = group.pivot_table(
        index="subject", columns="method", values=metric, aggfunc="mean"
    )
    wide = wide.dropna(axis=0, how="any")
    methods = list(wide.columns)
    return methods, wide.to_numpy()


def friedman_nemenyi(
    per_subject: pd.DataFrame,
    metric: str,
    min_subjects: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per (species, gt_tier) Friedman omnibus + Nemenyi post-hoc across methods.

    Enforces the MIN-N rule: any (species, gt_tier) whose common-subject block count is
    below ``min_subjects``, or that has fewer than 3 methods, is skipped and flagged
    ``underpowered=True`` (Friedman needs >= 3 treatments and adequate blocks).

    Parameters
    ----------
    per_subject : pandas.DataFrame
        Guarded per-subject table.
    metric : str
        Column to test (e.g. ``worst_orientation_dice``).
    min_subjects : int
        MIN-N threshold.

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        (friedman_df, nemenyi_df). Both may be empty if scipy/posthocs are missing.
    """
    friedman_rows: List[Dict[str, object]] = []
    nemenyi_rows: List[Dict[str, object]] = []
    if scipy_stats is None:
        return pd.DataFrame(friedman_rows), pd.DataFrame(nemenyi_rows)

    for (species, gt_tier), group in per_subject.groupby(["species", "gt_tier"]):
        methods, matrix = _dice_matrix_by_method(group, metric)
        n_subjects = matrix.shape[0]
        n_methods = len(methods)
        underpowered = n_subjects < min_subjects or n_methods < 3
        row: Dict[str, object] = {
            "species": species,
            "gt_tier": gt_tier,
            "metric": metric,
            "n_methods": n_methods,
            "n_common_subjects": n_subjects,
            "min_subjects": min_subjects,
            "underpowered": underpowered,
            "friedman_stat": float("nan"),
            "friedman_p": float("nan"),
            "test": "friedman",
        }
        if underpowered:
            row["note"] = "skipped: below MIN-N or <3 methods"
            friedman_rows.append(row)
            continue
        try:
            columns = [matrix[:, j] for j in range(n_methods)]
            stat, pval = scipy_stats.friedmanchisquare(*columns)
            row["friedman_stat"] = float(stat)
            row["friedman_p"] = float(pval)
            row["note"] = ""
        except ValueError as exc:
            row["note"] = f"friedman error: {exc}"
            friedman_rows.append(row)
            continue
        friedman_rows.append(row)

        # Nemenyi post-hoc only when the omnibus is significant and posthocs is available.
        if sp is not None and np.isfinite(row["friedman_p"]) and row["friedman_p"] < 0.05:
            try:
                posthoc = sp.posthoc_nemenyi_friedman(matrix)
                posthoc.index = methods
                posthoc.columns = methods
                for i, m_a in enumerate(methods):
                    for j, m_b in enumerate(methods):
                        if j <= i:
                            continue
                        nemenyi_rows.append({
                            "species": species,
                            "gt_tier": gt_tier,
                            "metric": metric,
                            "method_a": m_a,
                            "method_b": m_b,
                            "p_value": float(posthoc.iloc[i, j]),
                        })
            except Exception as exc:  # noqa: BLE001
                nemenyi_rows.append({
                    "species": species,
                    "gt_tier": gt_tier,
                    "metric": metric,
                    "method_a": "",
                    "method_b": "",
                    "p_value": float("nan"),
                    "error": str(exc),
                })

    return pd.DataFrame(friedman_rows), pd.DataFrame(nemenyi_rows)


# --- Orchestration -----------------------------------------------------------------------

def build_per_subject(raw: pd.DataFrame, success_dice: float, half_fail_dice: float) -> pd.DataFrame:
    """Reduce the raw long table to one robustness row per (method, species, gt_tier, subject)."""
    keys = ["method", "species", "gt_tier", "subject"]
    records: List[Dict[str, object]] = []
    for key_vals, cell in raw.groupby(keys):
        metrics_row = subject_robustness(cell, success_dice, half_fail_dice)
        record: Dict[str, object] = dict(zip(keys, key_vals))
        record.update(metrics_row)
        records.append(record)
    return pd.DataFrame(records)


def build_summary(per_subject: pd.DataFrame, n_boot: int, seed: int, min_subjects: int) -> pd.DataFrame:
    """Reduce per-subject robustness to one summary row per (method, species, gt_tier)."""
    metric_cols = [
        "canonical_dice",
        "mean_orientation_dice",
        "worst_orientation_dice",
        "orientation_drop",
        "success_rate",
        "angle_at_half_failure",
    ]
    keys = ["method", "species", "gt_tier"]
    records: List[Dict[str, object]] = []
    for key_vals, group in per_subject.groupby(keys):
        record: Dict[str, object] = dict(zip(keys, key_vals))
        n = int(group["subject"].nunique())
        record["n_subjects"] = n
        record["underpowered"] = n < min_subjects
        guard_vals = set(group.get("circularity_guard", pd.Series(dtype=object)).dropna().unique())
        record["circularity_guard"] = (
            "hand_edited_subset" if "hand_edited_subset" in guard_vals else "none"
        )
        for col in metric_cols:
            vals = pd.to_numeric(group[col], errors="coerce").to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            record[f"{col}_mean"] = float(np.mean(finite)) if finite.size else float("nan")
            lo, hi = bootstrap_ci(finite, n_boot=n_boot, seed=seed)
            record[f"{col}_ci_lo"] = lo
            record[f"{col}_ci_hi"] = hi
        stat, pval, n_pairs = paired_wilcoxon_canonical_vs_worst(group)
        record["wilcoxon_canonical_vs_worst_stat"] = stat
        record["wilcoxon_canonical_vs_worst_p"] = pval
        record["wilcoxon_n_pairs"] = n_pairs
        records.append(record)
    return pd.DataFrame(records)


def run(
    raw_dir: Path,
    out_dir: Path,
    min_subjects: int,
    success_dice: float,
    half_fail_dice: float,
    hand_edited_file: Optional[Path],
    n_boot: int,
    seed: int,
) -> Dict[str, Path]:
    """Full pipeline: load raw -> per-subject -> guard -> summary + stats -> write CSVs.

    Returns
    -------
    dict
        Map of output name to written path.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(raw_dir)
    if len(raw) == 0:
        raise SystemExit(f"No per-cell CSVs found under {raw_dir}")

    per_subject = build_per_subject(raw, success_dice, half_fail_dice)
    hand_edited = load_hand_edited_subset(hand_edited_file)
    per_subject = apply_circularity_guard(per_subject, hand_edited)

    summary = build_summary(per_subject, n_boot=n_boot, seed=seed, min_subjects=min_subjects)

    friedman_df, nemenyi_df = friedman_nemenyi(
        per_subject, metric="worst_orientation_dice", min_subjects=min_subjects
    )

    written: Dict[str, Path] = {}
    aggregate_path = out_dir / "aggregate.csv"
    per_subject.to_csv(aggregate_path, index=False)
    written["aggregate"] = aggregate_path

    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    # Report (never silently drop) cells where the method produced no mask at any
    # orientation. These are excluded from the Dice table because a refusal is not a
    # score of 0, but they MUST remain visible as "attempted, produced nothing".
    non_results_path = out_dir / "cannot_process.csv"
    nr = pd.DataFrame(_NON_RESULTS, columns=["method", "species", "subject", "category",
                                             "n_orientations", "reason", "source_file"])
    nr.to_csv(non_results_path, index=False)
    print(f"  wrote non-result cells: {non_results_path} ({len(_NON_RESULTS)} cells "
          f"produced no mask at any orientation)")
    if len(nr):
        for cat, n in nr["category"].value_counts().items():
            print(f"      {cat}: {n}")
    written["summary"] = summary_path

    friedman_path = out_dir / "friedman.csv"
    friedman_df.to_csv(friedman_path, index=False)
    written["friedman"] = friedman_path

    nemenyi_path = out_dir / "nemenyi.csv"
    nemenyi_df.to_csv(nemenyi_path, index=False)
    written["nemenyi"] = nemenyi_path

    print(f"[aggregate] raw rows={len(raw)} subjects={len(per_subject)} "
          f"summary cells={len(summary)}")
    for name, path in written.items():
        print(f"  wrote {name}: {path}")
    if sp is None:
        print("  NOTE: scikit-posthocs not importable -> nemenyi.csv is empty; "
              "pip install scikit-posthocs into the env.")
    return written


def build_parser() -> argparse.ArgumentParser:
    """CLI parser (separated for testability)."""
    default_root = Path(
        os.environ.get("BEXM", "/N/scratch/atsubhas/brain-extraction-methods")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=default_root / "results" / "raw")
    parser.add_argument("--out-dir", type=Path, default=default_root / "results")
    parser.add_argument("--min-subjects", type=int, default=8)
    parser.add_argument("--success-dice", type=float, default=0.90)
    parser.add_argument("--half-fail-dice", type=float, default=0.50)
    parser.add_argument(
        "--nhp-hand-edited-file",
        type=Path,
        default=None,
        help="File with one hand-edited NHP subject id per line (circularity guard).",
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(
        raw_dir=args.raw,
        out_dir=args.out_dir,
        min_subjects=args.min_subjects,
        success_dice=args.success_dice,
        half_fail_dice=args.half_fail_dice,
        hand_edited_file=args.nhp_hand_edited_file,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
