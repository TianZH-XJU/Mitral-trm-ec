# Cycle D topic-deviation review (D6 record)

Independent D6 reviewer: `d6-topic-review` (read-only; all hashes, ratios, counts, and mtimes recomputed from primary evidence). Verdict: **PASS D7**. Deviation counts: critical 0 / major 0 / minor 0.

## Change inventory (all 25 in-window files, all authorized)

- `docs/review_text_d_plan.md` — C7 handoff plan record (P1).
- `docs/review_text_d/comment4_user_text.md` — D0 verbatim receipt (P1/D0).
- `docs/review_text_d/main_pre_apply_snapshot.tex` — pre-apply snapshot (P1).
- `docs/review_text_d/staleness_record.md` — declined-promotion record (P2).
- `docs/review_text_d/geiping_venue_check.md` — venue verification, record-only (P3).
- `docs/review_text_d/result_analysis.md` — D5 record.
- `docs/review_text_d/topic_review.md` — this D6 record.
- `docs/review_e9_input_manifest_v3.json` — new manifest v3 (P4).
- `docs/review_response_consolidated.md` — consolidated response map (P5).
- `paper/acl/main.tex` (tracked) — the single authorized line-590 clause fix.
- `paper/acl/review_text_d/` (16 files) — candidate-dir compile inputs/outputs + `compile_report.json` (P1).

Tracked-modified baseline outside the window: the user's own 02:29–02:31 `paper/acl/` build/edit files, untouched by the cycle.

## Verified scope integrity

1. Canonical change is exactly one line (590: "4--7\%" -> "3.45--6.78\%"), evidence-backed (3.4478–6.7760% from three independent derivations; five-of-six EM equality holds with test s2 the exception); nothing else in the tex moved (labels, thresholds 0.85/0.90, NI margins, tables, TikZ, bib).
2. No promotion occurred: the user's `paper/acl/main.{pdf,aux,bbl,blg,log,out}` remain at 02:29–02:31; the staleness record matches reality (canonical PDF 599,225 B; current verified compile `review_text_d/main.pdf` 601,431 B `3cdcf586…`).
3. No comment-4 treatment leaked: search passages byte-identical to the snapshot; the receipt file is verbatim-only; the consolidated map's comment-4 row drafts nothing and defers to Cycle E; the Figure-1 remark is recorded as out of scope with no figure change promised.
4. `references.bib` untouched (`aa8b6c52…`), venue edit policy followed; the user's `geiping2025recurrent` bib addition survives intact.
5. Manifest v1/v2 byte-unchanged; v3 adds only the authorized sections with the 125-file list preserved; whole-repo sweep found exactly one mismatch (the authorized `main.tex` revision).
6. No in-window modifications under `results/`, `scripts/`, `tests/`, `runs/`; no model loading or decoding anywhere.
7. Git: HEAD `bc2dadf`, no new commits, 0 staged, 0 deleted tracked files; hash chain audit-time `d1a6ae5a` -> post-C `a9232621` -> current `28f0338e` verified.
8. Consolidated map spot-checks (7 pointers) all resolve; no claim exceeds evidence.
9. Figures hash-identical across all four `figures/` directories; no deletions anywhere (`docs/review_text_c/*`, `paper/acl/review_text_c{,_applied}/` fully present).

## Notes (not deviations)

- This file (`topic_review.md`) is the D6 persistence item the plan required; it records the verdict of the independent D6 review.
- `bibtex_stdout.txt` is auxiliary compile evidence within the authorized candidate outputs.
- D5's three minors are dispositioned in `result_analysis.md` (exit-code process claims, D3-verdict recording, "seven"->"six" wording corrected post-review); nothing was executed against stale wording.
- Directory mtimes updated as an unavoidable consequence of authorized writes.

Conclusion: Cycle D stayed exactly on topic — one authorized line in the canonical paper, the declined-promotion record, and the five documentation deliverables; nothing more, nothing reverted, nothing inferred.
