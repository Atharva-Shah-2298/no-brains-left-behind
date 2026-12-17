"""Build the LaTeX edition of the manuscript (paper/latex/) from paper/manuscript.md.

- abstract.tex / body.tex are generated with pandoc (natbib citations) from manuscript.md;
  main.tex (hand-written preamble, title block) includes them.
- Each figure is moved from the end of the markdown to just after the paragraph that first cites it ("Fig. N").
- figures/fig*.pdf (vector) are copied in; references.bib is the paper bibliography with non-ASCII cleaned for BibTeX.
- Compiles with latexmk (pdfLaTeX + BibTeX) and writes latex/main.pdf; builds the supplement
  (build_supplement_latex.py -> latex/supplement.pdf); zips both projects for Overleaf upload.
Usage (grg1): ~/miniconda3/envs/bex-harness/bin/python paper/build_latex.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
import zipfile
from pathlib import Path

import build_supplement_latex
HERE = Path(__file__).resolve().parent
LX = HERE / "latex"
PANDOC = str(Path.home() / "bex-grg1/tools/pandoc-3.6.4/bin/pandoc")


def pandoc(md: str) -> str:
    r = subprocess.run([PANDOC, "-f", "markdown", "-t", "latex", "--natbib", "--wrap=none"], input=md,
                       capture_output=True, text=True, check=True)
    return r.stdout


def main():
    text = (HERE / "manuscript.md").read_text()
    _, front, body = text.split("---", 2)
    abstract = re.search(r"abstract: \|\n(.*?)\n[a-z]+:", front, re.S).group(1)
    abstract = " ".join(l.strip() for l in abstract.splitlines())
    (LX / "abstract.tex").write_text(pandoc(abstract))

    # affiliation lines are in the main.tex title block
    body = body[body.index("# Introduction"):]

    # pull the figures out of the markdown
    figs = {}
    for m in re.finditer(r"!\[(.*?)\]\(figures/(fig(\d))\.png\)\{width=100%\}", body, re.S):
        figs[int(m.group(3))] = (m.group(1), m.group(2))
    body = re.sub(r"!\[.*?\]\(figures/fig\d\.png\)\{width=100%\}\n*", "", body, flags=re.S)
    body = body.replace("# References", "")
    latex = pandoc(body)
    # Nature style: superscript citation directly after the word or punctuation
    latex = re.sub(r"\s+\\citep\{", r"\\citep{", latex)
    latex = re.sub(r"\\citep\{([^}]*)\}([.,;:])", r"\2\\citep{\1}", latex)
    # section numbering off
    latex = re.sub(r"\\(sub)?section\{", lambda m: f"\\{m.group(1) or ''}section*{{", latex)

    # place each figure after the first paragraph that cites it
    paras = latex.split("\n\n")
    placed = set()
    out = []
    for p in paras:
        out.append(p)
        for n, (cap, name) in sorted(figs.items()):
            if n in placed:
                continue
            if re.search(rf"Fig\.~?\s?{n}[a-z,]*", p) and not p.lstrip().startswith("\\section"):
                cap_tex = pandoc(cap).strip()
                title, _, rest = cap_tex.partition("}")
                out.append("\\begin{figure}[tbp]\n\\centering\n"
                           f"\\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}\n"
                           f"\\caption{{{cap_tex}}}\n\\label{{fig:{n}}}\n\\end{{figure}}")
                placed.add(n)
    for n, (cap, name) in sorted(figs.items()):
        if n not in placed:
            out.append("\\begin{figure}[tbp]\n\\centering\n"
                       f"\\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}\n"
                       f"\\caption{{{pandoc(cap).strip()}}}\n\\end{{figure}}")
    latex = "\n\n".join(out)
    # Methods in a slightly smaller font, as in the journal
    latex = latex.replace("\\section*{Methods}", "\\clearpage\n\\section*{Methods}\n\\begingroup\\small")
    latex = latex.replace("\\section*{Acknowledgements}", "\\endgroup\n\\section*{Acknowledgements}")
    (LX / "body.tex").write_text(latex)

    # figures and bibliography
    (LX / "figures").mkdir(exist_ok=True)
    for p in sorted((HERE / "figures").glob("fig*.pdf")):
        shutil.copy2(p, LX / "figures" / p.name)
    bib = (HERE / "references_paper.bib").read_text()
    bib = unicodedata.normalize("NFC", bib)
    accents = {"é": "{\\'e}", "á": "{\\'a}", "ö": '{\\"o}', "ü": '{\\"u}', "ä": '{\\"a}', "è": "{\\`e}", "ñ": "{\\~n}",
               "í": "{\\'i}", "ó": "{\\'o}", "ç": "{\\c c}", "ø": "{\\o}", "–": "--", "—": "---", "’": "'", "‐": "-",
               "“": "``", "”": "''", "Ö": '{\\"O}', "Ü": '{\\"U}', "ś": "{\\'s}", "ł": "{\\l}", "ğ": "{\\u g}"}
    for k, v in accents.items():
        bib = bib.replace(k, v)
    bib = bib.replace("Petne{\\'h}{\\'a}zy", "Petneh{\\'a}zy")  # source entry misplaces the accent
    left = sorted({c for c in bib if ord(c) > 127})
    if left:
        print("non-ASCII left in bib:", left)
    (LX / "references.bib").write_text(bib)
    (LX / "latexmkrc").write_text("$pdf_mode = 1;\n$bibtex_use = 2;\n")

    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=LX, check=True,
                   stdout=subprocess.DEVNULL)
    log = (LX / "main.log").read_text(errors="replace")
    print("undefined refs:", len(re.findall(r"undefined", log)), "| overfull boxes:", log.count("Overfull"))
    build_supplement_latex.main()
    with zipfile.ZipFile(HERE / "manuscript_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in ["main.tex", "unicode.tex", "abstract.tex", "body.tex", "references.bib", "latexmkrc",
                  "supplement.tex", "unicode_supp.tex", "supp_toc.tex", "supp_tables.tex"]:
            z.write(LX / p, p)
        for p in sorted((LX / "figures").glob("*.pdf")):
            z.write(p, f"figures/{p.name}")
    # arXiv does not run BibTeX: ship the compiled .bbl; the supplement goes in as an ancillary PDF
    with zipfile.ZipFile(HERE / "manuscript_arxiv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in ["main.tex", "main.bbl", "unicode.tex", "abstract.tex", "body.tex"]:
            z.write(LX / p, p)
        for p in sorted((LX / "figures").glob("*.pdf")):
            z.write(p, f"figures/{p.name}")
        z.write(LX / "supplement.pdf", "anc/supplementary_information.pdf")
    print("wrote", LX / "main.pdf", LX / "supplement.pdf", HERE / "manuscript_overleaf.zip", "and",
          HERE / "manuscript_arxiv.zip")


if __name__ == "__main__":
    main()
