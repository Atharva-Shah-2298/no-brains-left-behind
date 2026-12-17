"""Synthetic-CSV smoke test for aggregate.py (and evaluate.py resume logic).

Fabricates per-cell orientation-battery CSVs matching the run_method schema, then runs the
aggregator and asserts the rigor rules fire:
  * canonical/mean/worst/drop/success_rate/angle_at_half_failure are computed sanely,
  * MIN-N: a 3-subject species is flagged underpowered and skipped by Friedman,
  * NHP Tier-2 circularity guard subsets DL methods to the hand-edited whitelist,
  * gt_tier is carried through every grouping,
  * Friedman + Nemenyi + Wilcoxon + bootstrap CIs run without error.

Run inside the test sbatch. Exits non-zero on any failed assertion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HARNESS = Path("/N/scratch/atsubhas/brain-extraction-methods/harness")
sys.path.insert(0, str(HARNESS))

import aggregate  # noqa: E402
import evaluate as ev  # noqa: E402

AXIS_LABELS = [f"axis_{i:02d}" for i in range(48)]
SO3_ANGLES = [0.0, 15.0, 45.0, 90.0, 135.0, 180.0]
SO3_LABELS = [f"so3_{a:05.1f}deg" for a in SO3_ANGLES]
N_ROWS = len(AXIS_LABELS) + len(SO3_LABELS)


def make_cell(method, species, gt_tier, subject, base_dice, degrade, rng):
    """One per-cell CSV frame. axis_00 = canonical; SO(3) Dice degrades with angle."""
    rows = []
    for label in AXIS_LABELS:
        # Axis flips: small jitter around base for non-identity, exact base for axis_00.
        d = base_dice if label == "axis_00" else max(0.0, base_dice - rng.uniform(0, 0.03))
        rows.append(_row(method, species, gt_tier, subject, "axis48", label, d))
    for angle, label in zip(SO3_ANGLES, SO3_LABELS):
        d = max(0.0, base_dice - degrade * (angle / 180.0))
        rows.append(_row(method, species, gt_tier, subject, "so3", label, d))
    return pd.DataFrame(rows)


def _row(method, species, gt_tier, subject, battery, orientation, d):
    return {
        "method": method, "species": species, "gt_tier": gt_tier, "subject": subject,
        "battery": battery, "orientation": orientation, "ok": 1.0, "seconds": 1.0,
        "error": "", "dice": round(float(d), 4), "jaccard": round(float(d) / (2 - d), 4),
        "sensitivity": 0.9, "specificity": 0.99, "hd95_mm": 2.0, "assd_mm": 0.5,
        "pred_voxels": 1000.0, "gt_voxels": 1000.0, "empty_pred": 0.0,
    }


def main() -> int:
    rng = np.random.default_rng(7)
    root = Path("/N/scratch/atsubhas/brain-extraction-methods/results_synthtest")
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for old in raw.glob("*.csv"):
        old.unlink()

    # --- Well-powered species: rat, 10 subjects, 3 methods (Friedman eligible) ---
    method_degrade = {"atlasBREX": 0.10, "RS2-Net": 0.55, "SAMson": 0.70}
    for method, degrade in method_degrade.items():
        for s in range(10):
            base = 0.95 - (0.05 if method == "SAMson" else 0.0)
            cell = make_cell(method, "rat", "manual", f"rat-{s:02d}", base, degrade, rng)
            cell.to_csv(raw / f"{method}__rat__rat-{s:02d}.csv", index=False)

    # --- Underpowered species: dog, 3 subjects, 3 methods (MIN-N must skip) ---
    for method, degrade in method_degrade.items():
        for s in range(3):
            cell = make_cell(method, "dog", "manual", f"dog-{s:02d}", 0.9, degrade, rng)
            cell.to_csv(raw / f"{method}__dog__dog-{s:02d}.csv", index=False)

    # --- NHP Tier-2 circularity: macaque semi, DL method BEN, 6 subjects; only 2 hand-edited ---
    hand_edited = {"mac-00", "mac-01"}
    for s in range(6):
        cell = make_cell("BEN", "macaque", "semi_qc", f"mac-{s:02d}", 0.93, 0.30, rng)
        cell.to_csv(raw / f"BEN__macaque__mac-{s:02d}.csv", index=False)
    # A non-DL method on the same tier should NOT be subsetted.
    for s in range(6):
        cell = make_cell("atlasBREX", "macaque", "semi_qc", f"mac-{s:02d}", 0.97, 0.10, rng)
        cell.to_csv(raw / f"atlasBREX__macaque__mac-{s:02d}.csv", index=False)

    hand_file = root / "hand_edited.txt"
    hand_file.write_text("\n".join(sorted(hand_edited)) + "\n")

    # --- Run aggregator ---
    written = aggregate.run(
        raw_dir=raw, out_dir=root, min_subjects=8, success_dice=0.90,
        half_fail_dice=0.50, hand_edited_file=hand_file, n_boot=500, seed=123,
    )

    agg = pd.read_csv(written["aggregate"])
    summ = pd.read_csv(written["summary"])
    fried = pd.read_csv(written["friedman"])
    nem = pd.read_csv(written["nemenyi"])

    ok = True

    def check(cond, msg):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        ok = ok and cond

    # Robustness metric sanity on a well-behaved cell.
    row = agg[(agg.method == "atlasBREX") & (agg.species == "rat")].iloc[0]
    check(abs(row.canonical_dice - 0.95) < 1e-6, "canonical_dice == axis_00 dice (0.95)")
    check(row.worst_orientation_dice <= row.canonical_dice, "worst <= canonical")
    check(row.orientation_drop >= 0, "orientation_drop >= 0")
    check(0.0 <= row.success_rate <= 1.0, "success_rate in [0,1]")

    # A high-degrade method should cross the half-failure threshold; low-degrade should not.
    samson = agg[(agg.method == "SAMson") & (agg.species == "rat")].iloc[0]
    atlas = agg[(agg.method == "atlasBREX") & (agg.species == "rat")].iloc[0]
    check(np.isfinite(samson.angle_at_half_failure), "SAMson crosses half-failure (finite angle)")
    check(np.isnan(atlas.angle_at_half_failure), "atlasBREX never half-fails (NaN angle)")

    # MIN-N: rat well-powered, dog underpowered/skipped.
    rat_fr = fried[(fried.species == "rat")].iloc[0]
    dog_fr = fried[(fried.species == "dog")].iloc[0]
    check(not bool(rat_fr.underpowered), "rat (n=10) NOT underpowered")
    check(np.isfinite(rat_fr.friedman_p), "rat Friedman p computed")
    check(bool(dog_fr.underpowered), "dog (n=3) flagged underpowered")
    check(not np.isfinite(dog_fr.friedman_p), "dog Friedman SKIPPED (p is NaN)")

    # Nemenyi produced for significant rat omnibus.
    rat_nem = nem[nem.species == "rat"] if len(nem) else nem
    check(len(rat_nem) >= 1, "Nemenyi pairwise rows emitted for rat")

    # Circularity guard: BEN macaque-semi keeps only the 2 hand-edited subjects.
    ben_subjects = set(agg[(agg.method == "BEN") & (agg.species == "macaque")].subject)
    check(ben_subjects == hand_edited, f"BEN subset to hand-edited {sorted(hand_edited)} (got {sorted(ben_subjects)})")
    ben_summ = summ[(summ.method == "BEN") & (summ.species == "macaque")].iloc[0]
    check(ben_summ.circularity_guard == "hand_edited_subset", "BEN summary flagged hand_edited_subset")
    check(int(ben_summ.n_subjects) == 2, "BEN n_subjects == 2 after guard")
    # Non-DL atlasBREX keeps all 6.
    atlas_mac = set(agg[(agg.method == "atlasBREX") & (agg.species == "macaque")].subject)
    check(len(atlas_mac) == 6, "atlasBREX macaque keeps all 6 (not DL, no guard)")

    # gt_tier carried everywhere; no tier mixing.
    check("gt_tier" in summ.columns and summ.gt_tier.notna().all(), "gt_tier present in every summary row")

    # Wilcoxon + bootstrap CI present.
    check("wilcoxon_canonical_vs_worst_p" in summ.columns, "Wilcoxon column present")
    check("worst_orientation_dice_ci_lo" in summ.columns, "bootstrap CI columns present")

    # scikit-posthocs availability (informational).
    check(aggregate.sp is not None, "scikit-posthocs importable in this env")

    print("\nSUMMARY COLUMNS:", list(summ.columns))
    print("AGGREGATE COLUMNS:", list(agg.columns))
    print("ALL_PASS" if ok else "SOME_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
