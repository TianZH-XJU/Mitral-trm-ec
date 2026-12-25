"""Replace the three inserted tables in the candidate with fresh renders
from the current (clean) rows JSON, with the final caption texts; and fix
the H4 dev sentence.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "paper" / "acl" / "review_text_h" / "main.tex"
ROWS = ROOT / "runs" / "gate_exp" / "supp" / "review_e10_latex_rows.json"

bs = chr(92)
HEAD = (bs + "setlength{" + bs + "abovecaptionskip}{1.5pt}\n"
        + bs + "setlength{" + bs + "belowcaptionskip}{1pt}\n"
        + bs + "scriptsize\n"
        + bs + "renewcommand{" + bs + "arraystretch}{0.88}\n"
        + bs + "setlength{" + bs + "tabcolsep}{2.5pt}\n")

CROSS_CAP = (
    "The frozen rule transferred unchanged to the other architectures on "
    "the official splits (EM %; $\\Delta$ vs.\\ forced $e_3$ in pp, 95% CI). "
    "Same frozen thresholds as Table~\\ref{tab:testgen}; matched baselines "
    "are calibrated on training examples only; Calls is the call count as "
    "\\% of forced $e_3$. NI$_{m}$ is the verdict at margin $m$: "
    "$\\checkmark$ non-inferior, $\\times$ worse, $?` inconclusive.".replace("?`", "?"))

BASE_CAP = (
    "Simple halting baselines and the KL exit (the successive-step rule of "
    "\\citealt{geiping2025recurrent}), per architecture and split: $\\Delta$ "
    "vs.\\ forced $e_3$ per seed in the order $s_0s_1s_2$ (pp), the widest "
    "per-seed CI, and calls as \\% of forced $e_3$. Random$\\times$3 = "
    "three stop-rate-matched repeats. NI$_{-0.5}$ per seed in $s_0s_1s_2$ "
    "order: $\\checkmark$ non-inferior, $\\times$ worse, $?` "
    "inconclusive. A KL exit scores successive-iteration divergence, so it "
    "always pays the next refinement: at least two calls per token. "
    "Matched settings are calibrated on training examples only.".replace("?`", "?"))

GRID_CAP = (
    "Non-inferiority of halting vs.\\ forced $e_3$ at five margins, "
    "recomputed from the stored per-sample outcomes with a 20{,}000-resample "
    "group-cluster bootstrap; boundary cells can flip between bootstrap "
    "draws (one: Vanilla RNN test $s_1$ at margin 0). Rows with zero "
    "discordant pairs state the exact one-sided 95\\% upper bound on the "
    "discordant rate. ni $=$ non-inferior, worse $=$ significantly worse, "
    "inc $=$ inconclusive.")


def table_env(label, caption, header, rows, colspec):
    return ("\\begin{table}[t]\n\\centering\n" + HEAD
            + "\\caption{" + caption + "}\n"
            + "\\label{" + label + "}\n"
            + "\\resizebox{\\columnwidth}{!}{%\n"
            + "\\begin{tabular}{" + colspec + "}\n\\toprule\n"
            + header + "\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n"
            + "\\end{tabular}%\n}\n\\end{table}\n\n")


def main():
    rows = json.load(open(ROWS, encoding="utf-8"))
    s = CAND.read_text(encoding="utf-8")

    fresh = {
        "tab:crossarch": table_env(
            "tab:crossarch", CROSS_CAP,
            "Arch & Split & $e_1$ & $e_3$ & Halt & $\\Delta_{e_3}$ [95\\% CI] "
            "& NI$_{-0.5}$ & Calls & NI$_{0}$ \\\\",
            rows["table4b_rows"], "@{}llccccccl@{}}".replace("}", "")),
        "tab:baselines": table_env(
            "tab:baselines", BASE_CAP,
            "Arch & Rule & Split & $\\Delta_{e_3}$ per seed & widest CI & "
            "Calls & NI$_{-0.5}$ \\\\",
            rows["tableA_rows"], "@{}lllcccl@{}"),
        "tab:nigrid": table_env(
            "tab:nigrid", GRID_CAP,
            "Entry & $-1$ & $-0.5$ & $-0.25$ & $-0.1$ & $0$ & "
            "zero discordant \\\\",
            rows["tableB_rows"], "@{}lccccc l@{}"),
    }

    for label, block in fresh.items():
        # locate the existing environment containing this label and swap it
        lpos = s.index("\\label{" + label + "}")
        start = s.rindex("\\begin{table}[t]", 0, lpos)
        end = s.index("\\end{table}\n\n", lpos) + len("\\end{table}\n\n")
        s = s[:start] + block + s[end:]

    # H4 dev sentence: name each seed's frozen base depth precisely
    old_dev = ("with $\\Delta$EM of $-0.10$, $-0.07$ and $+0.20$pp against "
               "forced $e_3$ and call ratios within 0.003 of the training "
               "folds")
    new_dev = ("with $\\Delta$EM of $-0.10$, $-0.07$ and $+0.20$pp against "
               "each seed's frozen base depth (forced $e_3$ for $s_0$ and "
               "$s_1$, forced $e_1$ for $s_2$) and call ratios within 0.003 "
               "of the training folds")
    assert s.count(old_dev) == 1, s.count(old_dev)
    s = s.replace(old_dev, new_dev)

    CAND.write_text(s, encoding="utf-8", newline="\n")
    print("three tables replaced with fresh renders; dev sentence fixed")
    print("TAB bytes remaining:", s.encode("utf-8").count(b"\t"))


if __name__ == "__main__":
    main()
