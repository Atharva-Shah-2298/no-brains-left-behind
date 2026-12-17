"""Promote the QC-accepted NA216 marmoset pseudo-GT to silver and re-score the saved marmoset masks against it
(MASK_PLAN.md steps 6-7, PROTOCOL §2).

Inputs (NA = ~/bex_data/marmoset/na216)
  NA/qc_click/ratings.csv                              click QC (na216_qcclick.py + serve.py): one rating per card
                                                       (good | fixable | bad), last row per card wins
  NA/masks_qcpending/qc_click_key_DO_NOT_SHARE.csv     card -> subject, variant (noshell | withshell)
  NA/masks_qcpending/qc_key_DO_NOT_SHARE.csv           item -> subject, is_blind_duplicate
  ~/bex_results/masks/marmoset/<na216|na216_T2w>/<method>/<subject>.nii.gz   saved predictions (input grid)
  ~/bex_results/raw_grg1/canonical/<method>__<na216|na216_T2w>__<subject>.csv  sweep rows scored vs the survey mask
Rules
  Per item: preferred variant = the higher-rated card (good > fixable > bad); a tie goes to noshell, the variant that
  matches the protocol brain definition (no extra-cerebral CSF). Decision: good -> accept, fixable -> minor_edit,
  bad -> reject. Per subject the first (non-duplicate) item decides; the blind duplicate gives the repeatability
  check. Only `accept` subjects become silver: minor_edit masks would need the edit first, reject stays survey.
Outputs
  NA/qc_pack/qc_marmoset_decisions.csv        the item sheet, filled
  NA/masks_qcpending/qc_subject_decisions.csv  per subject: decision, variant, repeat item agreement
  NA/manifest.tsv, NA/manifest_T2w.tsv         accepted rows -> noshell mask, gt_tier silver (originals kept once as
                                               *.survey_20261214)
  ~/bex_data/marmoset/na216_T2w/manifest.tsv   the 20 sweep T2WI subjects as dataset na216_T2w (the pseudo-GT is on
                                               the shared T1WI/T2WI grid; header origin offset of raw/mask is gone)
  raw CSVs of accepted subjects rewritten: every row with a saved mask re-scored with harness metrics.all_metrics,
  gt_tier silver, gt_voxels from the new GT; failed rows keep their status. Originals moved once to
  ~/bex_results/raw_grg1/_survey_scored_20261214/canonical/ and always re-scored from there (idempotent).
  benchmark/analysis/out/nsd_from_masks.csv: na216 rows moved to nsd_from_masks_na216_survey_20261214.csv, so
  nsd_from_masks.py re-scores them against the new GT.
Usage: python marmoset_silver.py [--jobs 16]   then nsd_from_masks.py --datasets na216,na216_T2w and the analysis chain
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common as C

sys.path.insert(0, str(C.HARNESS))
import metrics  # noqa: E402

NA = C.DATA / "marmoset" / "na216"
T2_DIR = C.DATA / "marmoset" / "na216_T2w"
TAG = "20261214"
ARCHIVE = C.RAW_GRG1 / f"_survey_scored_{TAG}" / "canonical"
RANK = {"good": 2, "fixable": 1, "bad": 0}
DECISION = {"good": "accept", "fixable": "minor_edit", "bad": "reject"}
GT_SOURCE = ("NA216 Label006 + band-limited GMM refinement (masks_qcpending PARAMS v2, noshell variant) + "
             f"single-rater blinded QC accept {TAG[:4]}-{TAG[4:6]}-{TAG[6:]} (qc_subject_decisions.csv)")


def read_tsv(p):
    with open(p, newline="") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        return r.fieldnames, list(r)


def write_tsv(p, fields, rows):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def resolve_qc():
    ratings = {}
    for r in csv.DictReader(open(NA / "qc_click" / "ratings.csv", newline="")):
        ratings[(r["qc_id"], r["card"])] = r  # last row per card wins
    key = {(r["qc_id"], r["card"]): r for r in csv.DictReader(open(NA / "masks_qcpending" / "qc_click_key_DO_NOT_SHARE.csv"))}
    items = list(csv.DictReader(open(NA / "masks_qcpending" / "qc_key_DO_NOT_SHARE.csv")))
    missing = sorted(set(key) - set(ratings))
    if missing:
        sys.exit(f"unrated cards: {missing}")
    sheet, by_item = [], {}
    for it in items:
        q = it["qc_id"]
        var = {key[(q, c)]["variant"]: ratings[(q, c)] for c in "AB"}
        assert {key[(q, c)]["subject_id"] for c in "AB"} == {it["subject_id"]}
        best = max(RANK[v["rating"]] for v in var.values())
        tops = [v for v in ("noshell", "withshell") if RANK[var[v]["rating"]] == best]
        pref = tops[0]  # noshell first: tie -> protocol brain definition
        notes = [f"click QC: noshell={var['noshell']['rating']}, withshell={var['withshell']['rating']}"]
        if len(tops) == 2:
            notes.append("tie -> noshell (protocol definition)")
        notes += [f"{v}: {var[v]['notes']}" for v in ("noshell", "withshell") if var[v]["notes"]]
        row = dict(subject=q, variant_preferred=pref, decision=DECISION[var[pref]["rating"]], notes="; ".join(notes),
                   rater=var[pref]["rater"], date=max(v["time"] for v in var.values())[:10])
        sheet.append(row)
        by_item[q] = (it, row, var)
    with open(NA / "qc_pack" / "qc_marmoset_decisions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["subject", "variant_preferred", "decision", "notes", "rater", "date"])
        w.writeheader()
        w.writerows(sheet)
    subj = {}
    for q, (it, row, var) in by_item.items():
        if it["is_blind_duplicate"] == "False":
            subj[it["subject_id"]] = dict(subject_id=it["subject_id"], qc_id=q, variant=row["variant_preferred"],
                                          decision=row["decision"], noshell=var["noshell"]["rating"],
                                          withshell=var["withshell"]["rating"], repeat_qc_id="", repeat_noshell="",
                                          repeat_withshell="", repeat_agree="")
    for q, (it, row, var) in by_item.items():
        if it["is_blind_duplicate"] == "True":
            s = subj[it["subject_id"]]
            s.update(repeat_qc_id=q, repeat_noshell=var["noshell"]["rating"], repeat_withshell=var["withshell"]["rating"],
                     repeat_agree=int(s["noshell"] == var["noshell"]["rating"]
                                      and s["withshell"] == var["withshell"]["rating"]))
    rows = sorted(subj.values(), key=lambda r: r["subject_id"])
    with open(NA / "masks_qcpending" / "qc_subject_decisions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def noshell(s):
    return str(NA / "masks_qcpending" / s / f"{s}_desc-noshell_mask.nii.gz")


def update_manifests(accepted, sweep_subjects):
    for name in ("manifest.tsv", "manifest_T2w.tsv"):
        p = NA / name
        bak = NA / f"{name}.survey_{TAG}"
        if not bak.exists():
            shutil.copy2(p, bak)
        fields, rows = read_tsv(bak)
        n = 0
        for r in rows:
            if r["subject_id"] in accepted:
                r.update(mask_path=noshell(r["subject_id"]), gt_tier="silver", gt_source=GT_SOURCE)
                n += 1
        write_tsv(p, fields, rows)
        print(f"{name}: {n} rows -> silver")
    # T2WI of the sweep subjects as dataset na216_T2w, read by common.load_manifests without --include-t2w
    fields, rows = read_tsv(NA / f"manifest.tsv.survey_{TAG}")
    out = []
    for r in rows:
        s = r["subject_id"]
        if s not in sweep_subjects:
            continue
        r = dict(r, dataset="na216_T2w", modality="T2w",
                 image_path=str(NA / "raw" / "i_T2WI" / f"T2WI_{s[4:]}.nii.gz"),
                 mask_path=str((NA / r["mask_path"]).resolve()))
        if s in accepted:
            r.update(mask_path=noshell(s), gt_tier="silver", gt_source=GT_SOURCE)
        out.append(r)
    T2_DIR.mkdir(exist_ok=True)
    write_tsv(T2_DIR / "manifest.tsv", fields, out)
    print(f"na216_T2w/manifest.tsv: {len(out)} subjects, {sum(r['gt_tier'] == 'silver' for r in out)} silver")


def rescore(job):
    import nibabel as nib
    src, dst, ds, method, subject, gt_path = job
    gi = nib.load(gt_path)
    gt = np.asanyarray(gi.dataobj).reshape(gi.shape[:3]) > 0.5
    spacing = tuple(float(z) for z in gi.header.get_zooms()[:3])
    with open(src, newline="") as fh:
        rd = csv.DictReader(fh)
        fields, rows = rd.fieldnames, list(rd)
    n_new = 0
    for r in rows:
        r["gt_tier"] = "silver"
        name = subject if r["orientation"] == "axis_00" else f"{subject}__{r['orientation']}"
        mp = C.MASKS / "marmoset" / ds / method / f"{name}.nii.gz"
        if C.fnum(r.get("ok")) == 1.0:
            if not mp.exists():
                return dst, f"ok row without saved mask: {mp}"
            pi = nib.load(str(mp))
            if pi.shape[:3] != gi.shape[:3] or not np.allclose(pi.affine, gi.affine, atol=1e-3):
                return dst, f"grid mismatch: {mp}"
            pred = np.asanyarray(pi.dataobj).reshape(pi.shape[:3]) > 0.5
            r.update({k: repr(float(v)) for k, v in metrics.all_metrics(pred, gt, spacing).items()})
            n_new += 1
        else:
            r["gt_voxels"] = repr(float(gt.sum()))
    # failed-only files carry no metric columns; keep the raw schema order and append what is new
    fields = fields + [k for r in rows for k in r if k not in fields]
    fields = list(dict.fromkeys(fields))
    tmp = dst + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, dst)
    return dst, f"ok {n_new}/{len(rows)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    subj = resolve_qc()
    print("decisions:", dict(Counter(r["decision"] for r in subj)), " variants:", dict(Counter(r["variant"] for r in subj)))
    rep = [r for r in subj if r["repeat_qc_id"]]
    print(f"blind repeats: {sum(r['repeat_agree'] for r in rep)}/{len(rep)} identical ratings;",
          [(r["subject_id"], r["noshell"], r["repeat_noshell"], r["withshell"], r["repeat_withshell"])
           for r in rep if not r["repeat_agree"]])
    accepted = {r["subject_id"] for r in subj if r["decision"] == "accept" and r["variant"] == "noshell"}
    other = [(r["subject_id"], r["decision"], r["variant"]) for r in subj if r["subject_id"] not in accepted]
    print(f"silver: {len(accepted)} subjects; kept survey: {other}")
    update_manifests(accepted, {r["subject_id"] for r in subj})

    ARCHIVE.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ds in ("na216", "na216_T2w"):
        for s in sorted(accepted):
            for p in sorted((C.RAW_GRG1 / "canonical").glob(f"*__{ds}__{s}.csv")):
                arch = ARCHIVE / p.name
                if not arch.exists():
                    shutil.copy2(p, arch)
                method = p.name.split("__")[0]
                jobs.append((str(arch), str(p), ds, method, s, noshell(s)))
    print(f"raw cells to re-score: {len(jobs)}")
    bad = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for dst, msg in ex.map(rescore, jobs, chunksize=4):
            if not msg.startswith("ok"):
                bad.append((dst, msg))
    print(f"re-scored {len(jobs) - len(bad)}; problems {len(bad)}", *bad[:20], sep="\n  ")

    nsd = C.OUT_DEFAULT / "nsd_from_masks.csv"
    if nsd.exists():
        with nsd.open(newline="") as fh:
            rd = csv.DictReader(fh)
            fields, rows = rd.fieldnames, list(rd)
        keep = [r for r in rows if r["dataset"] not in ("na216", "na216_T2w")]
        old = [r for r in rows if r["dataset"] in ("na216", "na216_T2w")]
        if old:
            arch = C.OUT_DEFAULT / f"nsd_from_masks_na216_survey_{TAG}.csv"
            with arch.open("a" if arch.exists() else "w", newline="") as fh:
                w = csv.DictWriter(fh, fields)
                if fh.tell() == 0:
                    w.writeheader()
                w.writerows(old)
            with nsd.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fields)
                w.writeheader()
                w.writerows(keep)
        print(f"nsd_from_masks.csv: moved {len(old)} na216 rows to the survey archive")


if __name__ == "__main__":
    main()
