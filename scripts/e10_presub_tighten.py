"""Tighten the pre-submission edits to restore the 8-page limit + fix the xref."""
from pathlib import Path

P = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main/paper/acl/main.tex")
s = P.read_text(encoding="utf-8")
B = chr(92)

EDITS = [
# fix the cross-ref properly (old string includes "Section~")
(r"and the Mamba probe (norm $\approx$1.3--1.5; $e_3$ exact match 0.246, below the 0.30 acceptance floor of Section~\ref{sec:exp}) is excluded from the four-architecture statistics.",
 r"and the Mamba probe (norm $\approx$1.3--1.5; $e_3$ exact match 0.246, below Table~\ref{tab:latstat}'s 0.30 floor) is excluded from the four-architecture statistics."),
# tighten the caption floor definition
(r"The single-seed Mamba probe ($e_3=0.246$, below the 0.30 exact-match acceptance floor that includes an architecture in these statistics) is descriptive only.",
 r"The single-seed Mamba probe ($e_3=0.246$, below the 0.30 exact-match floor for these statistics) is descriptive only."),
# tighten the Graves rewrite
(r"Universal Transformers apply recurrent self-attention to algorithmic and language-understanding tasks \citep{dehghani2019universal}, and adaptive computation time learns how much computation a recurrent network spends per input \citep{graves2016adaptive}.",
 r"Universal Transformers apply recurrent self-attention across language tasks \citep{dehghani2019universal}, and adaptive computation time learns how much computation a recurrent network spends \citep{graves2016adaptive}."),
# tighten the binomial sentence
(r"with none in 256 examples, the one-sided 95\% binomial upper bound on the discordant rate, treating examples as independent, is 1.16\%",
 r"with none in 256 examples, the one-sided 95\% binomial upper bound (independent examples) is 1.16\%"),
]

applied = 0
for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        print(f"SKIP (count={n}): {old[:70]}")
        continue
    s = s.replace(old, new)
    applied += 1
P.write_text(s, encoding="utf-8", newline="\n")
print(f"applied {applied}/{len(EDITS)}")
