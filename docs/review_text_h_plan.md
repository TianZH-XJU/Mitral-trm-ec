# Cycle H plan — paper integration of the Cycle-G results (minimal change)

Status: DRAFT prepared while the tfm gen worker finishes (est. ~05:40).
Nothing in paper/acl/ is modified yet. All numbers below marked [DATA]
are already final (gru/rnn/lstm official runs are complete); the tfm
cells fill mechanically when `scripts/e10_to_tables.py` is re-run on the
merged 4-arch report. Canonical hashes before H: main.tex e7c68b92…,
references.bib aa8b6c52…, main.pdf bec3cf6f… (11 pp, content ends p8).

## Preconditions
1. G5 result-analysis subagent has passed on the merged report.
2. G6 topic-deviation subagent has passed.
3. `python scripts/e10_merge_reports.py --out runs/gate_exp/supp/e10_crossarch_official.json runs/gate_exp/supp/e10_crossarch_official_{gru,rnn,lstm,tfm}.json` → then `python scripts/e10_to_tables.py` regenerates review_e10_latex_rows.json with tfm rows.

## Structural rule (user-approved)
No table moves; Tables 1–9 stay in place with content unchanged except
the micro-edits below; three new \scriptsize single-column tables
(tab:crossarch, tab:baselines, and 2–3 rows appended to the existing
sensitivity grid) cost ≈36–48 lines, paid from the compression menu
(§A of docs/review_text_h_compress.md if needed — the F-cycle menu:
scriptsize/arraystretch already at boundary; compress §5.2 prose after
Table A exists, related-work enumeration, duplicated §3/§4.3 process
sentences).

## Text hunks (exact old → new; each old string must occur exactly once)

### H1 §4.1 — official-split coverage (L466)
OLD: `they were not used to select any setting, and the other architectures are evaluated on the training subset only.`
NEW: `they were not used to select any setting; the other architectures use the same frozen thresholds, transferred unchanged (Table~\ref{tab:crossarch}).`

### H2 §5.2 — zero-CI sentence: add "one-sided" + official-split zero-width facts (L572)
OLD: `with none in 256 examples, the 95\% upper bound on the rate of discordant examples is 1.16\%, so the subset alone cannot establish non-inferiority at a margin of 0.5pp.`
NEW (G5-corrected: the zero-discordant GRU pairs are test s0 and GEN s2): `with none in 256 examples, the one-sided 95\% upper bound on the rate of discordant examples is 1.16\%, so the subset alone cannot establish non-inferiority at a margin of 0.5pp. Zero discordant pairs recur on the official splits (GRU test $s_0$, GRU generalization $s_2$, and five of six LSTM pairs), where the same bound drops to $0.10\%$ at $n{=}3{,}000$ and $0.014\%$ at $n{=}21{,}000$.`

### H3 §5.2 — baseline prose compression + exact e0 + KL-exit (L600)
OLD: `Matched on training examples to the stop rates of the frozen rule, random halting falls to the accuracy of forced $e_0$ (about 92\% on test, 0.3\% on generalization). A margin gate differs from the top-1 gate on at most one stored example per seed-split pair (never on test), so this is agreement of exact-match outcomes rather than token sequences; an entropy gate is 0.2pp lower on test but 0.8pp above forced $e_3$ for one generalization seed. The first gate alone gives the same exact match on five of the six pairs at 3.45--6.78\% more calls. Ten of the 21 generalization categories stay near zero for every policy.`
NEW: `Matched on training examples to the stop rates of the frozen rule, random halting collapses to forced-$e_0$ accuracy ($91.2$--$93.8\%$ on test; $0.17$--$0.47\%$ on generalization, against $e_0$'s $0.00$--$0.08\%$); the margin and entropy gates and the first gate alone track the top-1 gate within stored-example noise (Table~\ref{tab:baselines}). A KL exit must run the next refinement before it can score it, so it pays at least two calls per token: with the stop rate matched, it is worse than forced $e_3$ on three of six GRU pairs at $50$--$51\%$ of the calls; the fixed $5{\times}10^{-4}$ threshold keeps $e_3$ accuracy for $53$--$77\%$ of the calls (Table~\ref{tab:baselines}). Ten of the 21 generalization categories stay near zero for every policy.`
[G5-corrected: the fixed-KL call range is 53--77\% (tfm test reaches 53.3\%).]
[DATA] e0 ranges from E8 (91.233/93.833/91.933 test; 0.000/0.076/0.052 gen). KL numbers from the partial merge; re-lock from the final table rows.

### H4 §5.2 — dev sentence names the baseline (L602)
OLD: `against each seed's frozen base depth`
NEW: `against forced $e_3$`

### H5 tab:testgen caption — bootstrap unit (L585 area)
OLD: `Calls are the call ratios against $e_3$/$e_1$.}`
NEW: `Calls are the call ratios against $e_3$/$e_1$; CIs use a 5{,}000-resample group-cluster bootstrap over verb-skeleton groups.}`

### H6 §5.3 — metric count (L648)
OLD: `summarizes the six trajectory metrics`
NEW: `summarizes the four trajectory metrics`

### H7 tab:trans — caption n + blank NI cells (L703 area)
Caption OLD: `per-seed EM difference vs.\ forced $e_3$ (pp). $\checkmark$ $=$ non-inferior.}`
Caption NEW: `per-seed EM difference vs.\ forced $e_3$ (pp) on the 256-example training subset. $\checkmark$ $=$ non-inferior; $?$ $=$ no stored verdict.}`
Cells: the five empty NI cells (Vanilla RNN 0; LSTM 0/1/2; Transformer 0/1/2 — five blanks) each get `?`.
[CHECK at apply: exactly five blanks per the C-cycle audit.]

### H8 §1 Intro — gate boundary sentence (find the intro's contrast sentence at apply time)
Add after the sentence introducing the causal gate: `Unlike trained exits \citep{schuster2022calm} and zero-shot KL exits \citep{geiping2025recurrent}, the gate reads only the confidence of the step already executed, so it intercepts before the next refinement is paid, and the audit counts what actually ran.`

### H9 §2 Related work — measured KL-exit contrast (L52 tail)
OLD: `We study small supervised parsers of fixed maximum depth instead, and ask whether a causal gate is safe, what it saves in executed calls, and where it fails.`
NEW: `We study small supervised parsers of fixed maximum depth instead, and ask whether a causal gate is safe, what it saves in executed calls, and where it fails. On our frozen checkpoints the KL exit needs $48$--$77\%$ of forced $e_3$'s calls for accuracy the pre-refinement gate reaches at $25$--$36\%$, and the matched variant is worse on half of the GRU seed-split pairs (Section~\ref{sec:res-halt}).`
[G5-corrected: 48--77\% (rnn gen KL matched 48.1\%); 25--36\% (tfm test halting 25.4--25.6\%).]

### H10 Abstract — official coverage + 9-of-12 parenthetical (L35)
OLD: `For the GRU, the rule stays non-inferior to forced $e_3$ on the official test and generalization splits at 26--32\% of its calls, and matches forced $e_1$ on the test split with about half of its calls.`
NEW (G5-corrected, tfm-observed wording): `On the official test and generalization splits the rule stays non-inferior to forced $e_3$ for every GRU and LSTM seed and five of six Vanilla RNN seed--split pairs at 26--36\% of the forced-$e_3$ call count, and matches forced $e_1$ on the GRU test split with about half of its calls. On the Transformer the depth curves decide: the seed whose accuracy has settled after $e_1$ is statistically indistinguishable from forced $e_3$ on test and significantly better than it on generalization, while the two seeds whose accuracy still climbs after $e_1$ lose $0.7$--$2.6$pp on both splits.`
Plus, after `non-inferior on 9 of 12 architecture-seeds of a 256-example training subset`: `(the six zero-discordant cases bound the discordant rate at 1.16\%, one-sided 95\%)` — data-verified by G5.

### H11 Conclusion — coverage update (L727 area)
OLD: `For the GRU this also holds on the official test and generalization splits, at 26--32\% of the calls.`
NEW (G5-corrected, tfm-observed wording): `On the official test and generalization splits this also holds for the GRU at 26--32\% of the calls and for Vanilla RNN and LSTM at 29--36\%, with the same Vanilla RNN seed failing on test; on the Transformer, the seed whose depth curve settles after $e_1$ is indistinguishable from forced $e_3$ on test and significantly better than it on generalization, while the two seeds whose accuracy still climbs after $e_1$ lose $0.7$--$2.6$pp on both splits---the same depth-curve split the training subset showed.`

### H12 Limitations — coverage update (L737)
OLD: `Only the GRU was evaluated on the official test and generalization splits, and its thresholds were chosen on a GRU training fold; the conclusions for the other architectures rest on the 256-example training subset.`
NEW: `The official splits were evaluated with thresholds frozen on GRU training folds and transferred unchanged to the other architectures, whose matched baselines are calibrated on training examples only; the LSTM generalization seeds remain near zero EM, so its zero-width intervals reflect agreement among weak models rather than precision.`

## Style-audit hunks (user standard: defensive-hedging check, 2026-12-25)

Keyword pass found zero LLM clichés and zero code-artifact leakage;
43 not/never/only sentences were judged individually — 40 are legitimate
findings/definitions/protocol statements; 3 defensive constructions
(all added by earlier revision cycles) get the following fixes:

### H13 §4.2 — margin convention, drop the "不是A而是B" defense (L~476)
OLD: `We fixed this margin in advance as a reporting convention, not as a value derived from an application requirement. It is far below the spread between seeds:`
NEW: `The margin was fixed in advance as a reporting convention; it is far below the spread between seeds:`

### H14 §4.3 — latent-study scoping, causal-first order
OLD: `these are descriptive comparisons, not controlled cell ablations, since attention type and parameter count vary jointly.`
NEW: `since attention type and parameter count vary jointly across these architectures, the comparisons are descriptive rather than controlled ablations.`

### H15 §5.4 — merge the double disclaimer into one positive sentence
OLD: `Policies are selected on the inner fold before the outer fold is read, so Table~\ref{tab:alpha_confirm} reports one selected policy per seed for diagnosis, not for selection. The stored outer labels are DE for $s_0$, GA for $s_1$, and DE for $s_2$; seven current $s_0$ search files and two current $s_2$ files tie the stored inner-best EM, and the selected genotypes were not stored. The table therefore reports selected-policy outcomes, not an algorithm comparison.`
NEW: `Policies are selected on the inner fold before the outer fold is read, so the table reports one stored-label policy per seed (DE for $s_0$, GA for $s_1$, DE for $s_2$) as a diagnosis of the selection protocol; seven current $s_0$ and two current $s_2$ search files tie the stored inner-best EM, and the selected genotypes were not stored, so the table compares selection outcomes rather than algorithms.`
[NOTE: H15 conflicts with T7's caption edit only additively; both apply.]

## New tables (row sources: scripts/e10_to_tables.py output)

### tab:crossarch (after the §5.2 testgen paragraph; 18 rows + tfm's 6)
Skeleton:
```latex
\begin{table}[t]
\centering
\setlength{\abovecaptionskip}{1.5pt}\setlength{\belowcaptionskip}{1pt}
\scriptsize\renewcommand{\arraystretch}{0.88}\setlength{\tabcolsep}{2.5pt}
\caption{The frozen rule transferred unchanged to the other architectures
on the official splits (EM \%; $\Delta$ vs.\ forced $e_3$ in pp).
Same frozen thresholds as Table~\ref{tab:testgen}; matched baselines are
calibrated on training examples only.}
\label{tab:crossarch}
\begin{tabular}{@{}llccccccl@{}}
\toprule
Arch & Split & $e_1$ & $e_3$ & Halt & $\Delta_{e_3}$ [95\% CI] & NI$_{-0.5}$ & Calls & NI$_{0}$ \\
\midrule
<rows: table4b_rows, Arch column split as Arch/Seed>
\bottomrule
\end{tabular}
\end{table}
```

### tab:baselines (Table A; 20 rows + tfm's 2)
Skeleton: columns `Arch & Rule & Split & $\Delta_{e_3}$ per seed & widest CI & Calls (\% of $e_3$) & NI at $-0.5$pp`; rows from tableA_rows; caption notes the per-seed verdict string order ($s_0s_1s_2$), the KL billing floor (two calls per token), and Random$\times$3 = three stop-rate-matched repeats.

### Sensitivity grid (Table B — NEW table required; G5 correction)
The E9 five-margin grid table does NOT exist in main.tex (9 tables, no appendix); Cycle H ADDS a compact grid table (tab:nigrid): the committed E9 grid rows + the new e10 rows (tableB_rows from review_e10_latex_rows.json — 24 rows; aggregate LSTM's five zero-discordant pairs into one row if layout needs) + the zero-width-UB column (1.1634/0.0998/0.0143 for n=256/3000/21000). Caption sentence: recomputed with a 20,000-resample group-cluster bootstrap; boundary cells can flip between bootstrap draws (observed: one, Vanilla RNN test s1 at margin 0).

## Deviation register
- 2026-12-24 (G2, user-approved plan): KL-exit two tiers on rnn/lstm GEN is a superset of the plan matrix's 'not run' — kept for cross-arch KL uniformity with GRU, ~1 h cost; visible in tab:baselines.
- 2026-12-25 (G4): the plan's five run stages collapsed into four per-arch workers (smoke timing showed no contention); monitor subagent + sampler stayed active throughout.

## Layout budget
Added: tab:crossarch ≈ 26 lines, tab:baselines ≈ 27 lines, grid rows ≈ 4, text deltas ≈ +6 net (H2 +2, H3 −2, H8 +1, H9 +2, H10 +1, H12 +1, H1 ±0, H4/H5/H6/H7 ±0). Total ≈ +63 lines ≈ 1.2 columns → compress via: (a) §5.2 baseline prose −8 (done by H3), (b) related-work enumeration tightening −6, (c) §5.4 table-duplicated numbers −5, (d) §1 duplicated task description −4, (e) if still over: STOP and ask the user before restructuring (no appendix exists; creating one is outside the approved scope).

## Apply procedure (after G5+G6 pass)
1. Snapshot canonical main.tex/references.bib hashes.
2. Candidate dir paper/acl/review_text_h/ (copies), apply hunks with
   unique-occurrence checks (the C2 tooling pattern), generate rows from
   the final e10_to_tables.py output, compile (pdflatex; bibtex only if
   references.bib changed — it does NOT: geiping2025recurrent is already
   in the bib from Cycle C).
3. Verify: 8 content pages (pdftotext page map), 0 errors, no new
   overfull beyond the pre-existing one, all numbers in the new tables
   byte-match review_e10_latex_rows.json.
4. C-cycle-style dual review, then promote + promotion_record.json.

## Deviation register (layout, user-approved 2025-xx-xx option 1)
- Trigger: after 15 hunks + 3 tables, content overflowed to p9 (Tables 8-11 + ~22 prose
  lines); plan's contingency (e) fired; user chose: tab:nigrid -> appendix (after
  tab:baselines) + tab:testgen merged into tab:crossarch (new Delta-e1 column, 24
  values from e10_crossarch_official.json halting.vs_forced_e1).
- Applied: crossarch colspec 9->10 cols; caption retargeted to tab:halt12; testgen
  block deleted; prose ref retargeted; nigrid moved to appendix; appendix intro
  sentence extended.
- Additional approved-menu compressions applied (scripts/e10_h_compress2.py, 11 edits):
  RW enumerations (citations kept), S1 preview/meta-sentence cuts, S5.2 span/wall
  dedup, S5.3 internal dedup, conclusion duplicate clauses.
- Intermediate fix: review_e10_latex_rows.json 12 poisoned \times cells repaired
  (json round-trip clean).
- Result: 0 errors / 0 undefined / 1 pre-existing overfull / 12 pages; content ends
  p8 (Limitations starts p8 bottom); Tables 6-9 back on p8; appendix = Tables 10-11.
