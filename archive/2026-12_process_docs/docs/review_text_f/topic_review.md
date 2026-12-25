# Cycle F topic-deviation review (F6 record)

Independent F6 reviewer: `f6-topic-review` (read-only; git, hashes, diffs, pdfinfo/pdftotext, log greps recomputed from primary evidence). Verdict: **PASS F7**. Deviation counts: critical 0 / major 0 / minor 0.

## Change inventory (window start 2026-12-24 20:40) — 42 files, all in scope

- `paper/acl/main.tex` (F4 apply, `e7c68b92…`).
- `paper/acl/main.{pdf,aux,bbl,blg,log,out}` (F4b byte-promotion; byte-identical to the candidate compile).
- `docs/review_text_f_plan.md` (F plan).
- `docs/review_text_f/{main_pre_apply_snapshot.tex, promotion_record.json, result_analysis.md}` + `pre_promotion_snapshots/` (6 files).
- `docs/review_response_consolidated.md` (header hash + Cycle F section + D-staleness superseded line only).
- `paper/acl/review_text_e/{main_pdf_f0.txt, f0_p9_full.txt, f0_page_analysis.txt}` (F0 measurement artifacts + F5 correction append; additive, no E file modified).
- `paper/acl/review_text_f/` (21 files: inputs incl. 4 PNGs, 5 attempt scripts, compile outputs, bibtex_stdout.txt, compile_report.json).

No evidence files touched; no deletions; the user's `references.bib` edit preserved (02:29:45, pre-window).

## Verified scope fidelity

1. Zero paragraph changes: table-stripped byte-compare of canonical vs snapshot IDENTICAL; the diff is exactly 9 removed (8 `\footnotesize` + 1 caption) + 34 added (9+9 caption skips, 7 arraystretch, 8 scriptsize, 1 caption).
2. Caption trim justified: only the trailing scope sentence removed; the C-approved CI values and margin-0 verdict retained; the sentence survives nearly verbatim in Limitations and paraphrased in sec:data.
3. PDF promotion was a pure byte-copy (untouched fdb_latexmk/fls at Nov 17; log's internal 20:56 stamp vs 21:01:42 promotion mtimes); all 12 promotion-record hashes match; the user's replaced build preserved in snapshots; promoted PDF 11 pages, content ends page 8 (SRW-compliant).
4. No comment-treatment regression: all five rows and their evidence files unchanged; audits 900/0 and 818/0, CSVs 60/51 rows re-verified.
5. Standing constraints hold: figures identical across all six dirs; acl.sty/bst untouched; references.bib `aa8b6c52…` unchanged; snapshot chain `d1a6ae5a→a9232621→28f0338e→6405577c→e7c68b92` with diffs 22/2/16/43 = exactly the four approved applies; thresholds/margins untouched; no commits (HEAD `bc2dadf`), 0 staged.
6. F5 record accurate (PASS F6, 0/0/4, minors dispositioned and verified: log-note correction, f0 off-by-one correction append, F3-verdict gap noted, additive f0 artifacts).
7. No scope creep: table-internal layout only; no venue-rule violations; SRW outcome (12→11 pages) is the intended, recorded result; commit correctly deferred to F7.

## Notes (not deviations)

- Response map transcribed the user's method name with a one-character typo ("兑底" for "兜底") — corrected post-review in the map.
- F5's "surviving verbatim" is more precisely "nearly verbatim" (the compile report words it correctly).
- The plan's intermediate "~lines recovered" narration is approximate; all hard endpoints verified (21-line spill → 2-line residue → 0 spill; Conclusion on p8).
- Accepted residuals unchanged: review-mode line numbers, 71 font warnings, 1 overfull (framework block), title retains "Evolutionary Refinement" (user decision), Figure-1 remark out of scope (user instruction).
