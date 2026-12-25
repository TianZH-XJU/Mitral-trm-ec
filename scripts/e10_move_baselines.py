"""Move tab:baselines to an SRW appendix in the candidate main.tex."""
from pathlib import Path

CAND = Path(__file__).resolve().parents[1] / "paper" / "acl" / "review_text_h" / "main.tex"

s = CAND.read_text(encoding="utf-8").replace("\r\n", "\n")
CAND.write_text(s, encoding="utf-8", newline="\n")

start_marker = "\\begin{table}[t]\n\\centering\n\\setlength{\\abovecaptionskip}{1.5pt}\n\\setlength{\\belowcaptionskip}{1pt}\n\\scriptsize\n\\renewcommand{\\arraystretch}{0.88}\n\\setlength{\\tabcolsep}{2.5pt}\n\n\\caption{Simple halting baselines"
start = s.index(start_marker)
end = s.index("\\end{table}\n\n", start) + len("\\end{table}\n\n")
block = s[start:end]
s = s[:start] + s[end:]

anchor = "\\bibliography{references}\n\n\\end{document}"
assert s.count(anchor) == 1, s.count(anchor)
app = ("\\bibliography{references}\n\n"
       "\\appendix\n\n"
       "\\section{Simple Halting Baselines and the KL Exit}"
       "\\label{app:baselines}\n\n"
       "Table~\\ref{tab:baselines} lists the per-architecture baseline "
       "outlines on the official splits; every number is generated from "
       "the stored per-sample records.\n\n"
       + block + "\\end{document}")
s = s.replace(anchor, app)
CAND.write_text(s, encoding="utf-8", newline="\n")
print("moved to appendix; block lines:", block.count("\n"))
print("begin{table} count:", s.count("\\begin{table}"))
