"""Supplementary tables for the manuscript (paper/tables/*.md, pipe tables for pandoc).

S1 datasets: species, dataset, modality, GT tier, GT convention, scored subjects (from out/cells_v2.csv).
S2 methods: role, family, claimed species, version (registry_grg1.py; family from out/transfer_method_species.csv).
S3 claims: every claimed method x species pair on the species' primary stratum (out/claims_v2.csv) with the
   circularity statuses of its scored subjects (out/cells_v2.csv), so unaudited (`unknown`) pairs are visible.
Usage (grg1): ~/miniconda3/envs/bex-harness/bin/python paper/make_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "benchmark" / "analysis" / "out"
TAB = REPO / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "benchmark" / "harness"))
import registry_grg1 as R  # noqa: E402

ROLE = {"human_baseline": "human tool", "generalist": "multi-species", "specialist": "single-species"}
FAMILY = {"CM": "classical", "DL": "deep learning", "FM": "foundation model", "HY": "hybrid",
          "SYN": "synthetic-trained", "TA": "template/atlas"}


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines) + "\n"


cells = pd.read_csv(OUT / "cells_v2.csv", low_memory=False)
g = cells[(cells.source == "grg1") & cells.raw_path.notna() & (cells.tier_group != "survey")]

s1 = (g.drop_duplicates(["species", "dataset", "subject"])
      .groupby(["species", "dataset", "modality", "tier_group", "convention"]).size().reset_index(name="scans"))
s1.columns = ["Species", "Dataset", "Modality", "GT tier", "GT convention", "Scored scans"]
(TAB / "S1_datasets.md").write_text(md(s1))

fam = pd.read_csv(OUT / "transfer_method_species.csv")[["method", "family"]].drop_duplicates("method")
fam = dict(zip(fam.method, fam.family))
aud = pd.read_csv(REPO / "benchmark" / "audit" / "claims_audit.csv").fillna("")
EXPL = ("validated", "stated", "species_mode")
claims_of = {m: ", ".join(f"{s} ({lv.replace('species_mode', 'preset')})" for s, lv in zip(d.species, d.claim_level)
                          if lv in EXPL) for m, d in aud.groupby("method")}
rows = []
for m, e in sorted(R.REGISTRY.items(), key=lambda kv: (list(ROLE).index(kv[1]["role"]), kv[0])):
    presets = "; ".join(f"{k}: {v}" for k, v in e.get("presets", {}).items())
    rows.append(dict(Method=m, Role=ROLE[e["role"]], Family=FAMILY.get(fam.get(m, ""), fam.get(m, "")),
                     **{"Explicit claims (audit)": claims_of.get(m, ""),
                        "Declared before runs (registry)": ", ".join(e.get("claimed", ())),
                        "Per-species configuration": presets},
                     Version=e.get("version", e.get("env", "")),
                     Skipped=", ".join(e.get("skip", {}))))
(TAB / "S2_methods.md").write_text(md(pd.DataFrame(rows)))
cl = pd.read_csv(OUT / "claims_v2.csv")
cl = cl[cl.verdict_row == 1]
f3 = lambda x: "" if pd.isna(x) else f"{x:.3f}"  # noqa: E731
s3 = pd.DataFrame(dict(Species=cl.species, Method=cl.method, Role=cl.role.map(ROLE),
                       Claim=cl.claim_level.str.replace("species_mode", "preset"),
                       Guarded=cl.guarded.map({0: "no", 1: "yes"}), Scans=cl.n_subjects,
                       **{"Dice (ITT, mean)": cl.itt_dice_mean.map(f3), "Failure rate": cl.failure_rate.map(f3),
                          "90°/180° success": cl.battery_axis_success.map(f3),
                          "90°/180° success, upright-usable subjects": cl.battery_axis_success_if_upright_ok.map(f3),
                          "Oblique success (valid)": cl.battery_so3_success.map(f3),
                          "Rotation subjects (oblique-valid)": [f"{int(a)} ({int(b)})" for a, b in
                                                                zip(cl.battery_n, cl.battery_n_subj_so3_valid)],
                          "Circularity audit": cl.circ_statuses}))
(TAB / "S3_claims.md").write_text(md(s3))
# S5: the source-quoted claims audit behind every claimed pair (claim levels validated/stated/species_mode/generic)
a5 = aud[aud.claim_level != "none"].sort_values(["method", "species"]).copy()
a5["quote"] = a5.quote.str.replace("\n", " ", regex=False)
s5 = a5.rename(columns=dict(method="Method", species="Species", claim_level="Claim", quote="Quote",
                            source="Source"))[["Method", "Species", "Claim", "Quote", "Source"]]
(TAB / "S5_claims_audit.md").write_text(md(s5))
# S6: every explicit claim per primary dataset (unguarded subjects)
bd = pd.read_csv(OUT / "claims_by_dataset_v2.csv")
bd = bd[bd.claim_level.isin(EXPL)].sort_values(["species", "method", "dataset"])
s6 = pd.DataFrame(dict(Species=bd.species, Method=bd.method, Dataset=bd.dataset, Modality=bd.modality,
                       Scans=bd.n_subjects, **{"Dice (ITT, mean)": bd.itt_dice_mean.map(f3),
                                               "Failure rate": bd.failure_rate.map(f3)}))
(TAB / "S6_claims_by_dataset.md").write_text(md(s6))
# S7: evaluation practice of the 36 benchmarked methods in their own papers (source-quoted)
ev = pd.read_csv(REPO / "benchmark" / "audit" / "eval_audit.csv").fillna("")
for c in ("orientation_quote", "independence_quote", "gt_quote"):
    ev[c] = ev[c].str.replace("\n", " ", regex=False).str.slice(0, 220)
s7 = ev.rename(columns=dict(method="Method", orientation_tested="Orientation tested", test_independence="Independence",
                            gt_type="Reference masks", metrics="Metrics", source="Source"))[
    ["Method", "Orientation tested", "Independence", "Reference masks", "Metrics", "orientation_quote",
     "independence_quote", "gt_quote", "Source"]]
(TAB / "S7_eval_audit.md").write_text(md(s7))
u = cl[cl.guarded == 0]
print("S1", len(s1), "S2", len(rows), "S3", len(s3), "S5", len(s5), "S6", len(s6), "S7", len(s7))
