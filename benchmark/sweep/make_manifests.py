"""Build the v2 sweep manifests (absolute paths) in benchmark/sweep/manifests/.

Sources: ~/bex_data/human/manifest.tsv and ~/bex_data/<species>/<dataset>/manifest.tsv
(relative image/mask paths are resolved against the manifest's directory).

Outputs
  human_v2.tsv        all human subjects minus MB_Colin27-1 (PROTOCOL §10)            1,433
  human_T1w.tsv       human T1w subjects, the 958 v1 subjects first, then new_in_v2
  <species>.tsv       every dataset of rat, mouse, pig, rabbit, dog, macaque
  marmoset_cand.tsv   the 20 NA216 pseudo-GT candidates, T1WI (dataset na216) and
                      T2WI (dataset na216_T2w); mask = current atlas-union mask (survey tier,
                      rescored against the QC-verified pseudo-GT once it exists)
Column `independent` = 0 marks repeat scans (dog vienna_boch2023 = test-retest of
vienna_aon2024 dogs): run and scored, never pooled as independent subjects.

Usage: python make_manifests.py
"""
from __future__ import annotations

import csv
from pathlib import Path

DATA = Path("~/bex_data").expanduser()
OUT = Path(__file__).resolve().parent / "manifests"
COLS = ["subject_id", "species", "dataset", "image_path", "mask_path", "modality",
        "gt_tier", "independent", "new_in_v2"]
EXCLUDE = {("human", "MB_Colin27-1")}
REPEAT_DATASETS = {"vienna_boch2023"}
ANIMALS = ("rat", "mouse", "pig", "rabbit", "dog", "macaque")


def read(path: Path) -> list[dict]:
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            for k in ("image_path", "mask_path"):
                p = Path(r[k]).expanduser()
                r[k] = str(p if p.is_absolute() else (path.parent / p).resolve())
            if (r["species"], r["subject_id"]) in EXCLUDE:
                continue
            r["independent"] = "0" if r["dataset"] in REPEAT_DATASETS else "1"
            r.setdefault("new_in_v2", "")
            rows.append(r)
    return rows


def write(name: str, rows: list[dict]) -> None:
    missing = [r["image_path"] for r in rows if not Path(r["image_path"]).exists()]
    missing += [r["mask_path"] for r in rows if not Path(r["mask_path"]).exists()]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} missing files, e.g. {missing[:3]}")
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    human = read(DATA / "human" / "manifest.tsv")
    write("human_v2.tsv", human)
    t1 = [r for r in human if r["modality"] == "T1w"]
    write("human_T1w.tsv", sorted(t1, key=lambda r: r["new_in_v2"] == "1"))
    every = list(human)
    for sp in ANIMALS:
        rows = [r for m in sorted((DATA / sp).glob("*/manifest.tsv")) for r in read(m)]
        write(f"{sp}.tsv", rows)
        every += rows
    write("all_v2.tsv", every)   # human + animals (OOD and battery stages; marmoset excluded)
    na = DATA / "marmoset" / "na216"
    full = {r["subject_id"]: r for r in read(na / "manifest.tsv")}
    with (na / "mask_plan_candidates.tsv").open() as fh:
        cand = [r["subject_id"] for r in csv.DictReader(fh, delimiter="\t")]
    rows = []
    for sid in cand:
        r = full[sid]
        rows.append(r)
        t2 = dict(r, dataset="na216_T2w", modality="T2w",
                  image_path=r["image_path"].replace("/i_T1WI/T1WI_", "/i_T2WI/T2WI_"))
        rows.append(t2)
    write("marmoset_cand.tsv", rows)


if __name__ == "__main__":
    main()
