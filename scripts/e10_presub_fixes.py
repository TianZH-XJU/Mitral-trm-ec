"""Pre-submission audit fixes (user-approved minimal batch, 11 edits).
Each old string must occur exactly once. No table data or structure changes.
"""
from pathlib import Path

P = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main/paper/acl/main.tex")
s = P.read_text(encoding="utf-8")
B = chr(92)

EDITS = [
# 1. Graves attribution (intro)
(r"and Universal Transformers and recursive GRUs improve reasoning and semantic parsing \citep{dehghani2019universal,graves2016adaptive}.",
 r"Universal Transformers apply recurrent self-attention to algorithmic and language-understanding tasks \citep{dehghani2019universal}, and adaptive computation time learns how much computation a recurrent network spends per input \citep{graves2016adaptive}."),
# 2. scope the simple-baseline coverage (4.3)
(r"On the test and generalization splits, four simpler halting rules serve as baselines: the first gate alone, entropy and margin gates matched to the stop rates of the frozen rule, and random halting at those rates, with every baseline setting matched on training examples only.",
 r"Four simpler halting rules serve as baselines: the first gate alone, entropy and margin gates matched to the stop rates of the frozen rule, and random halting at those rates; the GRU runs them on both official splits and the LSTM and Vanilla RNN on test, with every baseline setting matched on training examples only (Table~\ref{tab:baselines})."),
# 4a. unify 256 naming (Table 3 caption)
(r"\caption{Threshold halting on the 256-example evaluation subset.",
 r"\caption{Threshold halting on the 256-example training subset."),
# 3. replace the false not-stored disclosure with the accurate record statement (5.4)
(r"Policies are selected on the inner fold before the outer fold is read, so Table~\ref{tab:alpha_confirm} reports one stored-label policy per seed (DE for $s_0$, GA for $s_1$, DE for $s_2$) as a diagnosis of the selection protocol; seven current $s_0$ search files and two current $s_2$ files tie the stored inner-best EM, and the selected genotypes were not stored, so the table compares selection outcomes rather than algorithms.",
 r"Policies are selected on the inner fold before the outer fold is read, so Table~\ref{tab:alpha_confirm} reports one stored-label policy per seed (DE for $s_0$, GA for $s_1$, DE for $s_2$) as a diagnosis of the selection protocol; every search stores its best genotype, its evaluation history, and the frozen feature statistics, so the table compares selection outcomes rather than algorithms."),
# 6a. define the 0.30 floor in the caption (Table 6)
(r"The single-seed Mamba probe ($e_3=0.246$, below the 0.30 gate) is descriptive only.",
 r"The single-seed Mamba probe ($e_3=0.246$, below the 0.30 exact-match acceptance floor that includes an architecture in these statistics) is descriptive only."),
# 6b. define it in the 5.3 text as well
(r"and the Mamba probe (norm $\approx$1.3--1.5, no $e_3$ gate passed) is excluded from the four-architecture statistics.",
 r"and the Mamba probe (norm $\approx$1.3--1.5; $e_3$ exact match 0.246, below the 0.30 acceptance floor of Section~\ref{sec:exp}) is excluded from the four-architecture statistics."),
# 8. name the table for example-resampling (4.2)
(r"Most intervals resample template groups, while the cross-architecture transfer intervals resample examples.",
 r"Most intervals resample template groups; the step-size transfer intervals (Table~\ref{tab:trans}) resample examples."),
# 9a. binomial assumption in 5.1 prose
(r"with none in 256 examples, the one-sided 95\% upper bound on the rate of discordant examples is 1.16\%",
 r"with none in 256 examples, the one-sided 95\% binomial upper bound on the discordant rate, treating examples as independent, is 1.16\%"),
# 9b. binomial assumption in the nigrid caption
(r"Rows with zero discordant pairs state the exact one-sided 95\% upper bound on the discordant rate.",
 r"Rows with zero discordant pairs state the exact one-sided 95\% binomial upper bound under independent examples."),
# 10. split the two KL exits in the intro
(r"On our frozen checkpoints the KL exit needs $48$--$77\%$ of forced $e_3$'s calls for accuracy the pre-refinement gate reaches at $25$--$36\%$, and the matched variant is worse on half of the GRU seed-split pairs (Section~\ref{sec:res-halt}).",
 r"On our frozen checkpoints the stop-rate-matched KL exit needs about half of forced $e_3$'s calls and the fixed $5\times10^{-4}$ variant at most $77\%$, for accuracy the pre-refinement gate reaches at $25$--$36\%$, and the matched variant is worse on half of the GRU seed-split pairs (Section~\ref{sec:res-halt})."),
# 11+12. conclusion scope qualifiers
(r"a causal threshold removes the remaining steps without losing accuracy on most architecture-seeds, while two seeds do lose accuracy (Vanilla RNN $s_2$ and Transformer $s_2$).",
 r"a causal threshold removes the remaining steps without losing accuracy on most architecture-seeds, while two seeds do lose accuracy on the 256-example subset (Vanilla RNN $s_2$ and Transformer $s_2$)."),
(r"the GRU seed-0 GA transfer policy is non-inferior on four of nine transfers.",
 r"the GRU seed-0 GA transfer policy is non-inferior on four of the nine diagnostic-subset transfers."),
]

applied = 0
for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        print(f"SKIP (count={n}): {old[:70]}")
        continue
    s = s.replace(old, new)
    applied += 1

# 7. Table 7 caption: make the abstract's four-examples claim verifiable
old_cap7 = r"(one example $=0.52$pp); win rate over all runs;"
new_cap7 = r"(one example $=0.52$pp; best single run $+4$ examples, GA on $s_1$); win rate over all runs;"
n = s.count(old_cap7)
print("cap7 count:", n)
if n == 1:
    s = s.replace(old_cap7, new_cap7)
    applied += 1

P.write_text(s, encoding="utf-8", newline="\n")
print(f"applied {applied}/{len(EDITS)+1} edits")
