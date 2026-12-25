"""Insert the three Cycle-H tables into the candidate main.tex.

Anchors (each must occur exactly once):
  A1 = the testgen paragraph's last sentence  -> tab:crossarch + tab:baselines
  A2 = the dev paragraph's last sentence      -> tab:nigrid
Rows come from runs/gate_exp/supp/review_e10_latex_rows.json verbatim;
nothing is retyped.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "paper" / "acl" / "review_text_h" / "main.tex"
ROWS = ROOT / "runs" / "gate_exp" / "supp" / "review_e10_latex_rows.json"

TEX_HEAD = ("\\setlength{\\abovecaptionskip}{1.5pt}\n"
            "\\setlength{\\belowcaptionskip}{1pt}\n"
            "\\scriptsize\n"
            "\\renewcommand{\\arraystretch}{0.88}\n"
            "\\setlength{\\tabcolsep}{2.5pt}\n")

TAB_CROSSARCH = """\\begin{table}[t]
\\centering
HEAD
\\caption{The frozen rule transferred unchanged to the other architectures on the official splits (EM \\%; $\\Delta$ vs.\\ forced $e_3$ in pp, 95\\% CI). Same frozen thresholds as Table~\\ref{tab:testgen}; matched baselines are calibrated on training examples only. NI$_{m}$ is the verdict at margin $m$: \\checkmark{} non-inferior, \\times{} worse, ? inconclusive.}
\\label{tab:crossarch}
\\begin{tabular}{@{}llccccccl@{}}
\\toprule
Arch & Split & $e_1$ & $e_3$ & Halt & $\\Delta_{e_3}$ [95\\% CI] & NI$_{-0.5}$ & Calls & NI$_{0}$ \\\\
\\midrule
ROWS
\\bottomrule
\\end{tabular}
\\end{table}

"""

TAB_BASELINES = """\\begin{table}[t]
\\centering
HEAD
\\caption{Simple halting baselines and the KL exit (Geiping et al., 2025-style successive-step rule), per architecture and split: $\\Delta$ vs.\\ forced $e_3$ per seed in the order $s_0s_1s_2$ (pp), the widest per-seed CI, and calls as \\% of forced $e_3$. Random$\\times$3 = three stop-rate-matched repeats. A KL exit scores successive-iteration divergence, so it always pays the next refinement: at least two calls per token. Matched settings are calibrated on training examples only.}
\\label{tab:baselines}
\\begin{tabular}{@{}lllcccl@{}}
\\toprule
Arch & Rule & Split & $\\Delta_{e_3}$ per seed & widest CI & Calls & NI$_{-0.5}$ \\\\
\\midrule
ROWS
\\bottomrule
\\end{tabular}
\\end{table}

"""

TAB_NIGRID = """\\begin{table}[t]
\\centering
HEAD
\\caption{Non-inferiority of halting vs.\\ forced $e_3$ at five margins, recomputed from the stored per-sample outcomes with a 20{,}000-resample group-cluster bootstrap; boundary cells can flip between bootstrap draws (one: Vanilla RNN test $s_1$ at margin 0). Rows with zero discordant pairs state the exact one-sided 95\\% upper bound on the discordant rate.}
\\label{tab:nigrid}
\\begin{tabular}{@{}lccccc l@{}}
\\toprule
Entry & $-1$ & $-0.5$ & $-0.25$ & $-0.1$ & $0$ & zero discordant \\\\
\\midrule
ROWS
\\bottomrule
\\end{tabular}
\\end{table}

"""


def main():
    rows = json.load(open(ROWS, encoding="utf-8"))
    tex = open(CAND, encoding="utf-8").read()

    anchor1 = ("Ten of the 21 generalization categories stay near zero "
               "for every policy.\n")
    anchor2 = ("none of the three meets the bound at a margin of "
               "$-0.1$pp or tighter.\n")
    assert tex.count(anchor1) == 1, f"anchor1 count {tex.count(anchor1)}"
    assert tex.count(anchor2) == 1, f"anchor2 count {tex.count(anchor2)}"

    t_cross = (TAB_CROSSARCH
               .replace("HEAD", TEX_HEAD)
               .replace("ROWS", "\n".join(rows["table4b_rows"])))
    t_base = (TAB_BASELINES
              .replace("HEAD", TEX_HEAD)
              .replace("ROWS", "\n".join(rows["tableA_rows"])))
    t_grid = (TAB_NIGRID
              .replace("HEAD", TEX_HEAD)
              .replace("ROWS", "\n".join(rows["tableB_rows"])))

    block = t_cross + t_base
    tex = tex.replace(anchor1, anchor1 + "\n" + block)
    tex = tex.replace(anchor2, anchor2 + "\n" + t_grid)
    open(CAND, "w", encoding="utf-8").write(tex)
    print(f"inserted tab:crossarch ({len(rows['table4b_rows'])} rows), "
          f"tab:baselines ({len(rows['tableA_rows'])} rows), "
          f"tab:nigrid ({len(rows['tableB_rows'])} rows)")


if __name__ == "__main__":
    main()
