"""Wrap the three new tables' tabulars in resizebox to fit the column.

Resizing only the tabular keeps the caption at full scriptsize.
"""
from pathlib import Path

CAND = Path(__file__).resolve().parents[1] / "paper" / "acl" / "review_text_h" / "main.tex"
s = CAND.read_text(encoding="utf-8")

targets = ["tab:crossarch", "tab:nigrid", "tab:baselines"]
for label in targets:
    begin = "\\begin{tabular}"
    lpos = s.index("\\label{" + label + "}")
    bpos = s.index(begin, lpos)
    epos = s.index("\\end{tabular}", bpos) + len("\\end{tabular}")
    block = s[bpos:epos]
    if "resizebox" in block:
        continue
    wrapped = ("\\resizebox{\\columnwidth}{!}{%\n" + block + "%\n}")
    s = s[:bpos] + wrapped + s[epos:]
CAND.write_text(s, encoding="utf-8", newline="\n")
print("resized:", targets)
