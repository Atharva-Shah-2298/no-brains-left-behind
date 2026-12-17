"""Claimed vs delivered: every method x species pair its authors claim, scored on that species' primary test set in
standard orientation, with lossless (axis) and oblique (SO(3)) rotation outcomes and threshold sensitivity.

Claims come from the source-quoted audit `benchmark/audit/claims_audit.csv` (claim_level validated | stated |
species_mode | generic | none, verbatim quote + source). Explicit claims = validated, stated, species_mode; generic
("any species/brain") claims are a separate set.

Primary test set per species (fixed, highest ground-truth tier, brain-only convention):
  human    NFBS, LPBA40, IBSR_v2, SynthStrip; T1-weighted scans only (every human tool claims T1w; not all claim
           other contrasts), gold
  macaque  uncw (gold)          marmoset na216 + na216_T2w (silver pseudo-GT)
  mouse    camri_ds002868, neat_c57bl (gold)          rat camri_ds002870 (gold)
  pig      larsen_idb5784165    rabbit spota_neonatal    dog vienna_aon2024, vienna_boch2023 (gold)
A claim is scored on the subjects of its species' primary set that are not circularity-guarded for that method
(proven/suspected train-test or GT-pipeline overlap); claims with no unguarded subject are "guarded-only".
Claims whose pair the pre-run registry tagged out_of_domain were run on the out-of-domain subset (10 subjects per
dataset); n_subjects shows it.

Inputs  out/cells_v2.csv (per-scan standard-orientation outcomes, ITT Dice), out/battery_cells_v2.csv (per-subject
        battery outcomes: success_rate over 36 orientations, axis_success over the 24 lossless cube rotations,
        so3_success_valid over the 12 oblique rotations restricted to those whose ground-truth round trip keeps Dice
        >= 0.9 (so3_ceiling.py; thin-slab grids lose brain out of the field of view); success = Dice >= 0.8),
        benchmark/audit/claims_audit.csv
Outputs out/claims_v2.csv            one row per (claim, guarded); verdict_row = the row that decides the claim
        out/claims_by_dataset_v2.csv per claim and primary dataset (unguarded subjects)
        out/claims_threshold_v2.csv  share of decided claims below each ITT Dice threshold 0.50-0.99, per claim set
Claim sets: claimed (all explicit), validated, core (explicit minus duplicated models and weak evidence, see CORE_DROP),
generic.
Usage: python claims_vs_delivered.py [--out DIR] [--audit CSV]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

EXPLICIT = ("validated", "stated", "species_mode")
PRIMARY = {
    "human": ({"NFBS", "LPBA40", "IBSR_v2", "SynthStrip"}, {"T1w"}),
    "macaque": ({"uncw"}, None),
    "marmoset": ({"na216", "na216_T2w"}, None),
    "mouse": ({"camri_ds002868", "neat_c57bl"}, None),
    "rat": ({"camri_ds002870"}, None),
    "pig": ({"larsen_idb5784165"}, None),
    "rabbit": ({"spota_neonatal"}, None),
    "dog": ({"vienna_aon2024", "vienna_boch2023"}, None),
}
# sensitivity "core" set: drop claims that duplicate another claim's model, or rest on weak evidence
CORE_DROP = {("antsxmouse", "mouse"): "same network as antspynet (pipeline adds N4 only)",
             ("bet2", "human"): "same BET2 algorithm as fsl_bet",
             ("animalwarper", "mouse"): "only a -feature_size hint in the help text",
             ("animalwarper", "rat"): "only a -feature_size hint in the help text",
             ("nhp", "human"): "human data were the pretraining base, not a release target"}


def in_primary(df):
    keep = np.zeros(len(df), bool)
    for sp, (dsets, mods) in PRIMARY.items():
        m = (df.species == sp) & df.dataset.isin(dsets)
        if mods is not None:
            m &= df.modality.isin(mods)
        keep |= m.to_numpy()
    return df[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(C.OUT_DEFAULT))
    ap.add_argument("--audit", default=str(C.BENCH / "audit" / "claims_audit.csv"))
    a = ap.parse_args()
    out = Path(a.out)
    audit = pd.read_csv(a.audit)
    level = {(m, s): lv for m, s, lv in zip(audit.method, audit.species, audit.claim_level)}

    cells = pd.read_csv(out / "cells_v2.csv", low_memory=False)
    cells = cells[(cells.source == "grg1") & cells.raw_path.notna() & cells.itt_dice.notna()
                  & cells.tier_group.isin(["gold", "silver"])]
    cells = in_primary(cells)
    cells["claim_level"] = [level.get((m, s), "none") for m, s in zip(cells.method, cells.species)]
    cells = cells[cells.claim_level.isin(EXPLICIT + ("generic",))]
    cells["failed"] = cells.status.isin(sorted(C.FAILED)).astype(float)

    bat = pd.read_csv(out / "battery_cells_v2.csv")
    bat = bat[(bat.source == "grg1") & bat.tier_group.isin(["gold", "silver"])]
    mod = cells.drop_duplicates(["species", "dataset", "subject"]).set_index(["species", "dataset", "subject"]).modality
    bat["modality"] = [mod.get((s, d, j), "") for s, d, j in zip(bat.species, bat.dataset, bat.subject)]
    bat = in_primary(bat[bat.modality != ""])

    rows, by_ds = [], []
    for (m, sp, gd), d in cells.groupby(["method", "species", "circ_guard"]):
        b = bat[(bat.method == m) & (bat.species == sp) & (bat.circ_guard == gd)]
        rows.append(dict(species=sp, method=m, role=d.role.iloc[0], claim_level=level[(m, sp)],
                         registry_claimed=int((d.domain == "in_domain").any()), guarded=int(gd),
                         core=int((m, sp) not in CORE_DROP and level[(m, sp)] in EXPLICIT),
                         n_subjects=len(d), datasets=";".join(sorted(d.dataset.unique())),
                         itt_dice_mean=d.itt_dice.mean(), dice_ok_median=d.loc[d.status == "ok", "dice"].median(),
                         failure_rate=d.failed.mean(),
                         battery_n=len(b), battery_success_rate=b.success_rate.mean() if len(b) else np.nan,
                         battery_axis_success=b.axis_success.mean() if len(b) else np.nan,
                         battery_so3_success=b.so3_success_valid.mean() if len(b) else np.nan,
                         battery_so3_success95=b.so3_success_valid95.mean() if len(b) else np.nan,
                         battery_n_so3_valid=b.n_so3_valid.sum() if len(b) else 0,
                         battery_n_subj_so3_valid=int((b.n_so3_valid > 0).sum()) if len(b) else 0,
                         # lossless reorientation among subjects whose standard orientation already works
                         battery_axis_success_if_upright_ok=(b.loc[b.std_dice >= 0.8, "axis_success"].mean()
                                                             if (b.std_dice >= 0.8).any() else np.nan),
                         battery_worst_dice_median=b.worst_dice.median() if len(b) else np.nan,
                         circ_statuses=",".join(sorted(set(d.circ_status.astype(str))))))
        if gd == 0:
            for ds, e in d.groupby("dataset"):
                by_ds.append(dict(species=sp, method=m, claim_level=level[(m, sp)], dataset=ds, modality=";".join(
                    sorted(e.modality.unique())), n_subjects=len(e), itt_dice_mean=e.itt_dice.mean(),
                    failure_rate=e.failed.mean()))
    res = pd.DataFrame(rows)
    unguarded = set(zip(res.loc[res.guarded == 0, "method"], res.loc[res.guarded == 0, "species"]))
    res["verdict_row"] = [int(g == 0 or (m, s) not in unguarded) for m, s, g in zip(res.method, res.species, res.guarded)]
    res = res.sort_values(["species", "itt_dice_mean"], ascending=[True, False])
    res.to_csv(out / "claims_v2.csv", index=False)
    pd.DataFrame(by_ds).to_csv(out / "claims_by_dataset_v2.csv", index=False)

    v = res[res.verdict_row == 1]
    ex = v[v.claim_level.isin(EXPLICIT)]
    sets = {"claimed_unguarded": ex[ex.guarded == 0],
            "validated_unguarded": ex[(ex.guarded == 0) & (ex.claim_level == "validated")],
            "core_unguarded": ex[(ex.guarded == 0) & (ex.core == 1)],
            "guarded_only": ex[ex.guarded == 1],
            "generic_unguarded": v[(v.guarded == 0) & (v.claim_level == "generic")]}
    thr = []
    for name, sel in sets.items():
        for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
            thr.append(dict(set=name, threshold=t, n_pairs=len(sel),
                            share_below=float((sel.itt_dice_mean < t).mean()) if len(sel) else np.nan))
    pd.DataFrame(thr).to_csv(out / "claims_threshold_v2.csv", index=False)

    reg = set(zip(cells.loc[cells.domain == "in_domain", "method"], cells.loc[cells.domain == "in_domain", "species"]))
    aud = {k for k, lv in level.items() if lv in EXPLICIT}
    print(f"explicit claims {len(aud)}; registry-only {sorted(reg - aud)}; audit-only {sorted(aud - reg)}")
    for name, sel in sets.items():
        if not len(sel):
            continue
        s = ", ".join(f"<{t:.2f}: {int((sel.itt_dice_mean < t).sum())}" for t in (0.70, 0.80, 0.85, 0.90, 0.95))
        print(f"{name}: n={len(sel)}  {s}")
    r = sets["claimed_unguarded"]
    r = r[r.battery_n > 0]
    print(f"rotation-tested unguarded explicit claims: {len(r)} (subjects per claim median {r.battery_n.median():.0f})")
    for col in ("battery_axis_success", "battery_so3_success"):
        print(f"  {col}: median {r[col].median():.3f}; claims >= 0.9: {int((r[col] >= 0.9).sum())}; "
              f">= 0.5: {int((r[col] >= 0.5).sum())}")
    print(f"wrote claims_v2.csv ({len(res)}), claims_by_dataset_v2.csv ({len(by_ds)}), claims_threshold_v2.csv")


if __name__ == "__main__":
    main()
