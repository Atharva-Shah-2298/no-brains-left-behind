"""Typeset the Supplementary Information (paper/latex/supplement.tex) from paper/supplement.md.

supplement.md (written by build_paper.sh) holds every supplementary table as a caption paragraph plus a pipe table.
Each table becomes a landscape longtable with column widths chosen per table (COLS below), repeated header rows and
alternate row shading. Cell markdown (`code`, **bold**) is converted; LaTeX specials are escaped. Characters that
neither inputenc nor unicode*.tex know are reported and transliterated.
Usage (grg1, after build_paper.sh): ~/miniconda3/envs/bex-harness/bin/python paper/build_supplement_latex.py
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
LX = HERE / "latex"

# column specs per supplementary table (landscape A4 text width ~ 267 mm)
COLS = {
    1: "P{2.2cm}P{4.6cm}P{2.4cm}P{2cm}P{4.6cm}>{\\raggedleft\\arraybackslash}p{2cm}",
    2: "P{2.3cm}P{1.8cm}P{1.9cm}P{4.2cm}P{3.4cm}P{5.6cm}P{3.9cm}P{1.1cm}",
    3: "P{1.5cm}P{2.5cm}P{1.9cm}P{1.6cm}P{1.2cm}" + ">{\\raggedleft\\arraybackslash}p{1.1cm}" * 6
       + "P{1.9cm}P{3.6cm}",
    4: "P{1.8cm}P{2.6cm}P{16.2cm}P{4.8cm}",
    5: "P{2.3cm}P{1.5cm}P{1.8cm}P{11.3cm}P{8.3cm}",
    6: "P{1.6cm}P{3cm}P{4cm}P{2.6cm}" + ">{\\raggedleft\\arraybackslash}p{1.6cm}" * 3,
    7: "P{2cm}P{1.5cm}P{1.8cm}P{1.6cm}P{2.3cm}P{3.9cm}P{3.9cm}P{4cm}P{3.4cm}",
}
SMALL = {3: "\\scriptsize", 4: "\\scriptsize", 5: "\\scriptsize", 7: "\\tiny"}
KNOWN = set("°≥≤≈−×±ρδταΔ⁻⁴³†…→∗∘µ‐ﬃﬁ–—’‘“”§éèáíóúüöäçñøàâêîôûëïÁÉÖÜÅåøłś")


def esc(s: str) -> str:
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("<", "\\textless{}"),
                 (">", "\\textgreater{}"), ("|", "\\textbar{}")):
        s = s.replace(a, b)
    return s.replace("\\textbackslash\\{\\}", "\\textbackslash{}")


def cell(s: str) -> str:
    s = s.strip()
    parts = re.split(r"(`[^`]*`)", s)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append("\\texttt{" + esc(p[1:-1]) + "}")
        else:
            q = esc(p)
            q = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", q)
            out.append(q)
    s = "".join(out)
    # allow breaks in long identifiers and paths
    s = s.replace("\\_", "\\_\\allowbreak{}").replace("/", "/\\allowbreak{}").replace(";", ";\\allowbreak{}")
    return s


def translit(text: str, unknown: set) -> str:
    out = []
    for ch in text:
        if ord(ch) < 128 or ch in KNOWN:
            out.append(ch)
        else:
            unknown.add(ch)
            out.append(unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode() or "?")
    return "".join(out)


def split_row(line: str) -> list:
    # pipe table row; protocol log cells never contain an unescaped |, generated tables replace | with /
    return [c for c in line.strip().strip("|").split("|")]


def main():
    md = (HERE / "supplement.md").read_text()
    md = md.split("---", 2)[2]
    unknown = set()
    md = translit(md, unknown)
    if unknown:
        print("transliterated characters:", sorted(unknown))
    blocks = re.split(r"^# ", md, flags=re.M)[1:]
    toc, body = [], []
    for b in blocks:
        head, _, rest = b.partition("\n")
        m = re.match(r"Supplementary Table (\d+)\. (.*)", head.strip())
        n, title = int(m.group(1)), m.group(2)
        lines = rest.strip("\n").splitlines()
        cap = [l for l in lines if not l.startswith("|")]
        rows = [l for l in lines if l.startswith("|")]
        caption = cell(" ".join(l.strip() for l in cap if l.strip()))
        header = [cell(c) for c in split_row(rows[0])]
        data = [split_row(r) for r in rows[2:]]
        ncol = len(header)
        data = [(r + [""] * ncol)[:ncol] for r in data]
        toc.append(f"\\item \\hyperref[supp:{n}]{{Supplementary Table {n}. {esc(title)}}}")
        hdr = " & ".join("\\textbf{" + h + "}" for h in header) + " \\\\"
        tex = [f"\\clearpage\n\\section*{{Supplementary Table {n}. {esc(title)}}}\\label{{supp:{n}}}",
               f"\\captext{{{caption}}}",
               "{" + SMALL.get(n, "\\footnotesize") + "\\sffamily",
               f"\\rowcolors{{2}}{{rowshade}}{{white}}",
               f"\\begin{{longtable}}{{{COLS[n]}}}",
               "\\toprule", hdr, "\\midrule\\endfirsthead",
               f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Supplementary Table {n}, continued}}}}\\\\",
               "\\toprule", hdr, "\\midrule\\endhead",
               "\\bottomrule\\endlastfoot"]
        assert len(re.findall(r"[Pp]\{", COLS[n])) == ncol, (n, ncol)
        for r in data:
            tex.append(" & ".join(cell(c) for c in r) + " \\\\")
        tex += ["\\end{longtable}", "}"]
        body.append("\n".join(tex))
    (LX / "supp_toc.tex").write_text("\n".join(toc) + "\n")
    (LX / "supp_tables.tex").write_text("\n\n".join(body) + "\n")
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"], cwd=LX,
                   check=True, stdout=subprocess.DEVNULL)
    log = (LX / "supplement.log").read_text(errors="replace")
    print("pages:", re.search(r"Output written on supplement.pdf \((\d+) pages", log).group(1),
          "| overfull:", log.count("Overfull \\hbox"), "| undefined:", log.count("undefined"))


if __name__ == "__main__":
    main()
