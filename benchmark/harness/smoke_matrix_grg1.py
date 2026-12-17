"""Method x species status matrix from the grg1 smoke log (latest row per cell wins).

Usage: python smoke_matrix_grg1.py [--tsv ~/bex-grg1/smoke/smoke_results.tsv] [--detail]
       [--update-doc ../methods_grg1/RUNNABILITY_GRG1.md]
Prints a markdown table: cell = status[/dice] (ok cells show Dice vs the smoke GT, or the
mask volume in mL when the smoke subject has no GT). --detail adds one line per non-ok cell
with its error excerpt.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import registry_grg1 as R

ABBR = {"ok": "ok", "failed_crash": "crash", "failed_timeout": "timeout",
        "failed_empty": "empty", "failed_grid": "grid", "skipped_by_design": "skip",
        "infra_missing": "infra", "no_smoke_subject": "-"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=str(Path("~/bex-grg1/smoke/smoke_results.tsv").expanduser()))
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--update-doc", default="", dest="doc",
                    help="replace the block between <!-- SMOKE_MATRIX_START/END --> in this file")
    a = ap.parse_args()
    last: dict[tuple[str, str], dict] = {}
    with open(a.tsv) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m = R.ALIASES.get(r["method"], r["method"])
            last[(m, r["species"])] = r
    methods = list(R.REGISTRY) + sorted({m for m, _ in last} - set(R.REGISTRY))
    lines = ["| method | " + " | ".join(R.SPECIES) + " |",
             "|---|" + "---|" * len(R.SPECIES)]
    for m in methods:
        cells = []
        for sp in R.SPECIES:
            r = last.get((m, sp))
            if not r:
                cells.append("n/t")
                continue
            s = ABBR.get(r["status"], r["status"])
            if r["status"] in ("ok", "failed_empty"):
                s += f" {float(r['dice']):.2f}" if r.get("dice") else f" {r['vol_ml']}mL"
            cells.append(s)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    if a.detail:
        lines.append("")
        for (m, sp), r in sorted(last.items()):
            if r["status"] not in ("ok",):
                err = " ".join(r["error"].split())[:300].replace("|", "/")
                lines.append(f"- `{m}` / {sp}: **{r['status']}** rc={r['rc']} {r['seconds']}s "
                             f"({r['device']}): {err}")
    text = "\n".join(lines)
    if a.doc:
        doc = Path(a.doc).read_text()
        head, rest = doc.split("<!-- SMOKE_MATRIX_START -->", 1)
        _, tail = rest.split("<!-- SMOKE_MATRIX_END -->", 1)
        Path(a.doc).write_text(f"{head}<!-- SMOKE_MATRIX_START -->\n{text}\n"
                               f"<!-- SMOKE_MATRIX_END -->{tail}")
    print(text)


if __name__ == "__main__":
    main()
