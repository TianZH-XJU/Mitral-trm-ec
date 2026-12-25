# Cycle H modification list — anchored to the user's PDF (main (6).pdf)

> AUTHORITATIVE SOURCE: docs/review_text_h_plan.md (G5+G6 amended).
> This file is the user-facing summary; where they disagree (T2 pair
> list, T3 fixed-KL range 53-77%, T9 48-77% / 25-36%, N3 = NEW grid
> table tab:nigrid, T7 blank cells = Vanilla RNN s0 + LSTM s0/s1/s2 +
> Transformer s2, five cells), THE PLAN WINS.


Baseline: the PDF the user supplied, SHA-256 bec3cf6f95438e41… (= the
current canonical main.pdf, 11 pages; content ends p8; Limitations p9;
references p9+). Archived at docs/review_text_h/original_main_6.pdf.
No edit has been applied yet; this list is the review object.

Legend: [ready] all numbers final; [tfm] numbers complete when the
Transformer gen worker finishes (merged automatically by
scripts/e10_to_tables.py).

## New tables (three, all \scriptsize single-column, no existing table moves)

- N1. **tab:crossarch** — inserted right after the §5.2 baseline paragraph
  (PDF p6–7, after the "random halting falls…" paragraph near Table 4 /
  tab:testgen). 24 rows: Vanilla RNN / LSTM / Transformer on official test
  (3,000) and gen (21,000), columns Arch·Seed·Split·e1·e3·Halt·Δe3 [95% CI]·
  Calls(%e3). [ready for rnn/lstm rows; tfm rows pending]
- N2. **tab:baselines** — inserted next to it (p6–7). 22 aggregated rows:
  Gate 0 only / Entropy / Margin / Random×3 (rnn+lstm test) and the two
  KL-exit rules (all archs), columns per-seed Δe3, widest CI, calls
  (%e3), NI verdict string. [ready except tfm's 2 rows]
- N3. **Sensitivity-grid rows** — appended to the existing five-margin
  grid table (appendix; the E9 table), 2–3 rows + zero-width-UB column
  (1.1634% / 0.0998% / 0.0143% for n=256/3000/21000). [ready]

## Text edits (12 hunks)

- T1 (p4, §4.1): "…and the other architectures are evaluated on the
  training subset only." → "…; the other architectures use the same
  frozen thresholds, transferred unchanged (Table 5b)." [ready]
- T2 (p6, §5.2): add "one-sided" before "95% upper bound"; append the
  official-split zero-width facts (GRU test s0 + gen s2 and five LSTM pairs;
  0.10% at n=3,000; 0.014% at n=21,000). [ready]
- T3 (p6, §5.2 baseline paragraph): replace the four baseline sentences
  with two sentences + exact forced-e0 values (91.2–93.8% test,
  0.00–0.08% gen) + the KL-exit result (fixed δ: e3 accuracy at 63–77%
  calls; matched: worse on 3/6 GRU pairs at 51% calls) + pointers to
  tab:baselines. [ready except tfm range]
- T4 (p7, §5.2 dev sentence): "against each seed's frozen base depth" →
  "against forced e3". [ready]
- T5 (p7, tab:testgen caption): add "CIs use a 5,000-resample
  group-cluster bootstrap over verb-skeleton groups." [ready]
- T6 (p7, §5.3): "summarizes the six trajectory metrics" → "four"
  (two more are reported in the text). [ready]
- T7 (p8, tab:trans caption + cells): caption gains "on the 256-example
  training subset" and "∅ = no stored verdict"; the five blank NI cells
  get "?". [ready]
- T8 (p1–2, §1 intro): one sentence after the gate introduction —
  "Unlike trained exits (CALM) and zero-shot KL exits (Geiping et al.,
  2025), the gate reads only the confidence of the step already
  executed, so it intercepts before the next refinement is paid, and the
  audit counts what actually ran." [ready]
- T9 (p2, §2 related work, after the Geiping sentence): add the measured
  contrast — the KL exit needs 51–77% of forced-e3's calls for accuracy
  the pre-refinement gate reaches at 26–36%. [tfm range]
- T10 (p1 abstract): "For the GRU, the rule stays non-inferior …" →
  coverage sentence for all four architectures at 26–36% of calls (one
  Vanilla RNN seed fails, as on the training subset) + after "9 of 12":
  "(the six zero-discordant cases bound the discordant rate at 1.16%,
  one-sided 95%)". [tfm for the four-architecture wording]
- T11 (p8, conclusion): extend the GRU official-splits sentence with
  Vanilla RNN / LSTM at 29–36% + the recurring failing seed + a tfm
  clause. [tfm]
- T12 (p9, Limitations): "Only the GRU was evaluated on the official
  …" → thresholds frozen on GRU training folds and transferred unchanged;
  matched baselines calibrated on training examples only; the LSTM gen
  seeds stay near zero EM, so their zero-width intervals reflect
  agreement among weak models rather than precision. [ready]

## Style-audit additions (user standard, four dimensions; scanned 2026-12-25)

Pass 1 (keywords): zero LLM clichés (crucial/underscore/delve/…), zero
code-artifact leakage, zero blog rhetoric; the single "merely" is a
technical contrast (rewriting vs storing) — kept. 43 not/never/only
sentences judged individually: 40 legitimate (findings, definitions,
statistical protocol, one-place boundary statements); 3 defensive
constructions fixed by:

- T13 (p4, §4.2): "We fixed this margin in advance as a reporting
  convention, not as a value derived from an application
  requirement. It is far below…" → "The margin was fixed in advance as a
  reporting convention; it is far below…" (drops the 不是A而是B defense;
  the spread data carries the justification).
- T14 (p5, §4.3): "these are descriptive comparisons, not controlled
  cell ablations, since attention type and parameter count vary jointly."
  → "since attention type and parameter count vary jointly across these
  architectures, the comparisons are descriptive rather than controlled
  ablations." (causal-first order).
- T15 (p8, §5.4): three consecutive confession sentences ("for diagnosis,
  not for selection" / "genotypes were not stored" / "not an algorithm
  comparison") merged into ONE positive sentence: "Policies are selected
  on the inner fold before the outer fold is read, so the table reports
  one stored-label policy per seed (DE for $s_0$, GA for $s_1$, DE for
  $s_2$) as a diagnosis of the selection protocol; seven current $s_0$
  and two current $s_2$ search files tie the stored inner-best EM, and
  the selected genotypes were not stored, so the table compares
  selection outcomes rather than algorithms."

Passes 2 (topic-sentence outline) and 3 (number-masking) run on the
candidate build at apply time, when pagination and the new tables are
real; every hunk's replacement text above already leads with its claim.

## Layout budget
+3 tables ≈ 55–60 rendered lines; text deltas ≈ +6 net; T3's compression
recovers ≈ 8. If the build spills past p8, tab:baselines moves to the
appendix (SRW: appendix pages do not count).

## Procedure after user approval + G5/G6 passes
merge 4 arch reports → e10_to_tables.py regenerates rows (tfm included)
→ candidate dir apply with unique-occurrence checks → pdflatex build →
verify 8 content pages + every number byte-matches the generated rows →
dual review → promote + record.
