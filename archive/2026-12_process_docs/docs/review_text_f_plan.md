# Cycle F plan — SRW 8-content-pages compression (user-requested at program closure)

Trigger and authorization: at E7 closure the user answered three questions: (a) commit — "一次性全部提交" (one commit of everything, excluding unrelated pre-existing untracked files); (b) canonical PDF — "最小化改动 段落不变" (minimal-change sync; paragraphs unchanged); (c) SRW page limit — "需要现在压缩", then chose the method "排版优先+兜底": try layout-only first (paragraphs byte-unchanged), and if that cannot close the gap, fall back to minimal text trimming that preserves all results, numbers, citations, and claims — authorized in this cycle without re-asking.

SRW rule (verified via the official SRW 2025 CFP/FAQ): 8 pages of content + unlimited references and appendices; the Limitations section does not count toward the limit.

## F0 — measured baseline (from the Cycle E verified compile, paper/acl/review_text_e/main.pdf)

- 12 total pages; Conclusion starts on page 8 and its last ~21 text lines (PDF lines 572–592, four short paragraphs: end of the depth-conclusion paragraph, the latent paragraph, the secondary-result paragraph, and the TRACER coda) spill onto page 9's left column; Limitations fills the rest of that column; References start on page 9 (left column, below Limitations; the right column is references from the top).
- Page-8 floats: tab:latstat (Table 6, table*), tab:opt5 (7), tab:alpha_confirm (8), tab:trans (9). Page-7 floats: tab:halt12 (3, table*), tab:testgen (4), tab:wall (5). Page-6: tab:depth (2), fig:transitions (3). Page-5: fig:framework (1), fig:depth (2). Page-4: tab:models (1).
- Target: Conclusion must end within page 8 → recover ~21 lines (~0.32 column).

## F1 — method attempts (all in the candidate dir paper/acl/review_text_f/; scripts f1_layout_attempt1..5.py kept as process evidence)

- Attempt 1: `\renewcommand{\arraystretch}{0.92}` inside the 7 body tables (halt12, testgen, wall, latstat, opt5, alpha_confirm, trans). Recovered ~4 lines.
- Attempt 2: `\footnotesize` → `\scriptsize` on the four page-8 tables (latstat, opt5, alpha_confirm, trans; matches tab:testgen's existing scriptsize precedent; caption follows the body size as in tab:testgen). Recovered ~4 more lines.
- Attempt 3: `\scriptsize` also on halt12, wall, depth, models; uniform `\setlength{\abovecaptionskip}{3pt}\setlength{\belowcaptionskip}{2pt}` in all 9 table environments. Recovered ~8 more lines.
- Attempt 4: arraystretch 0.92 → 0.90; caption skips 3pt/2pt → 2pt/1pt. Recovered ~1 more line (spill down to 2 lines).
- Attempt 5: arraystretch 0.90 → 0.88; abovecaptionskip 2pt → 1.5pt. No further boundary change — layout levers exhausted at a 2-line spill.
- Fallback (authorized): removed ONE redundant caption sentence — tab:testgen's trailing "Only the GRU was evaluated on these splits, with thresholds chosen on a GRU training fold." — which is duplicated nearly verbatim in the Limitations section (line 710: "Only the GRU was evaluated on the official test and generalization splits, and its thresholds were chosen on a GRU training fold") and paraphrased in sec:data (line 466). No result, number, citation, or claim removed; no paragraph touched.

## Final F edit set (11 diff hunks, 43 changed lines vs canonical 6405577c…)

1. arraystretch 0.88 in 7 tables (halt12, testgen, wall, latstat, opt5, alpha_confirm, trans).
2. scriptsize (from footnotesize) in 8 tables (halt12, wall, depth, models, latstat, opt5, alpha_confirm, trans); tab:testgen already scriptsize.
3. abovecaptionskip 1.5pt + belowcaptionskip 1pt in all 9 table environments.
4. tab:testgen caption: removed the one redundant scope sentence.
5. NOTHING else: all prose paragraphs, figures, TikZ, bib, results, numbers, citations, thresholds, margins byte-unchanged; title unchanged.

## Acceptance criteria (F2)

- Compile clean (0 errors, 0 LaTeX warnings, 0 undefined refs/cites) in the isolated candidate dir.
- Content (through Conclusion) ends within page 8; Limitations and References begin on page 9+ (Limitations does not count toward the 8-page content limit).
- bbl byte-identical to prior cycles (no citation changes); figures byte-identical.
- Record the page-count change (12 → 11) as the intended outcome of this cycle (unlike C/D/E where 12 was the stability expectation).

## F3–F7

- F3: fact review (no factual content changed; the removed caption sentence's information survives verbatim in Limitations; all numbers/citations intact) + technical review (LaTeX health, readability of scriptsize tables, float integrity, no overfull regressions, boundary verified).
- F4: snapshot + apply to canonical main.tex.
- F4b: canonical PDF promotion per the user's decision (b): byte-promote the F candidate's main.pdf + 5 aux files with pre-promotion snapshots and promotion_record.json.
- F5/F6: result-analysis and topic-deviation reviews, records persisted to docs/review_text_f/.
- F7: closure — response-map Cycle F note, one git commit of everything per user decision (a) (excluding unrelated pre-existing untracked files), goal closure audit.
