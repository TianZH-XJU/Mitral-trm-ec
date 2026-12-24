# Cycle D result analysis (D5 record)

Independent D5 reviewer: `d5-result-analysis` (read-only, all hashes and ratios recomputed from primary evidence). Verdict: **PASS D6**. Counts: critical 0 / major 0 / minor 3 (non-blocking, dispositioned below). Scope: all Cycle D deliverables per `docs/review_text_d_plan.md`.

## Deliverables and their verified state

1. **Comment-4 receipt (D0)**: `docs/review_text_d/comment4_user_text.md` holds the reviewer's original message verbatim, including the duplicated leading fragment of the paste, with disposition notes only (no drafted response; Figure 1 remark recorded as out of scope). Comment 4 verbatim: "The evolutionary search gains seem quite small. I'd keep this as a secondary finding and focus more on early halting and latent dynamics." Treatment deferred to Cycle E.
2. **Canonical PDF decision (D0)**: user chose keep-as-is; no promotion executed. `docs/review_text_d/staleness_record.md` documents that `paper/acl/main.pdf` (599,225 bytes, 2026-12-24 02:31:42) predates the Cycle C apply (12:24) and Cycle D apply (13:13), and names the current verified compile (`paper/acl/review_text_d/main.pdf`).
3. **Clause fix (D1–D4)**: canonical `paper/acl/main.tex` = `28f0338ed3005ffedc809ec30d0144e34dac0bb843f6c4772a1854050fa5cc6f` (56,958 bytes), byte-identical to the D3-reviewed candidate, differing from the pre-apply snapshot (`a9232621834d6586815a10039ad39df23a1e055e9da05df47504b0cb3255244a`) at exactly line 590: "4--7\%" -> "3.45--6.78\%".
   - Ratio verification (per-sample JSONLs, exact integer totals): test s0 3.5890%, s1 3.4478% (min), s2 4.1390%; gen s0 6.0833%, s1 5.5646%, s2 6.7760% (max) — rounds to 3.45–6.78. Five of six pairs have equal EM; test s2 is the exception (halting 2906 vs gate0 2904 of 3000). Cross-checks from the summary JSON (min 3.4478 / max 6.7766) and CSV agree on the rounded range.
   - Candidate compile: 12 pages, 601,431 bytes, PDF SHA-256 `3cdcf5861c49314689b1068f0f8d484ab69637fa8f3a0768d7b4651dc70ac1ec`; 0 errors, 0 LaTeX warnings, 1 overfull, 14 underfull, 71 font warnings, clean blg; report `paper/acl/review_text_d/compile_report.json` (all recorded hashes reproduced by D5).
   - Manifest integrity: of the 125 `docs/review_e9_input_manifest_v2.json` entries, exactly one file differs on disk — `paper/acl/main.tex` (audit-time `d1a6ae5a…` -> `28f0338e…`); 0 missing.
4. **Venue check (P3)**: `docs/review_text_d/geiping_venue_check.md`; NeurIPS 2025 proceedings listing confirmed (proceedings.neurips.cc `3b01972cf…` abstract+PDF, virtual poster 117966, OpenReview `S3GhJooWIC`); title and nine authors match the bib entry exactly; no bib edit needed or made; `references.bib` unchanged at `aa8b6c528cf2c268d1c49c0e66ecaa09d2210e70acc3918500ac73865fdfc8a7`.
5. **Manifest v3 (P4)**: `docs/review_e9_input_manifest_v3.json` (`e42986e3cde05074a025d9979c9175e410accab40050713a199e3403ab7eff24`); v1 (`061fcfd3…`) and v2 (`4abff364…`) byte-unchanged; files list byte-preserved from v2; four figure hashes match disk and are identical across all four `figures/` directories; `post_audit_revisions` values match the actual audit-time, Cycle C, and Cycle D hashes.
6. **Consolidated response map (P5)**: `docs/review_response_consolidated.md`; 20+ evidence pointers spot-checked by D5 and all resolve (E8 audit 900 checks / E9 audit 818 checks, both passed with 0 failures; CSV row counts 60 / 51; table and section labels exist; all five comment quotes verbatim-match the receipt file; comment-4 row drafts nothing).

## D3 review verdicts (recorded here per D5 minor 2)

- `d3-fact-review`: **PASS D4**, critical 0 / major 0 / minor 0. Independently reproduced the six ratios across three data derivations, the five-of-six EM equality, every compile-report hash and log count, and confirmed no other number on line 590 moved.
- `d3-technical-review-text`: **PASS D4**, critical 0 / major 0 / minor 3 (directory-entry mtime nuance from creating `review_text_d/`; two unreferenced PNGs are inert canonical copies; pass-4 log overwritten by the extra pass, with the rerun reason recorded verbatim). Confirmed the candidate differs from canonical by exactly the one clause (byte-identity proof over all 714 lines), the compile stayed inside the candidate dir, `paper/acl/` files outside review dirs were untouched, the bbl is byte-identical to the Cycle C applied bbl, and no comment-4 content entered the candidate.

## Cycle-window integrity (D5 items D, I, J)

- Only `paper/acl/main.tex` (13:13:13) was modified in `paper/acl/` during the cycle window; everything else is either the user's pre-existing 02:29–02:31 edits or new untracked `review_text_d/` content.
- Git: HEAD `bc2dadf` (no new commits), 0 staged files, tracked-modified set confined to the 8 known `paper/acl/` files; all Cycle D additions are untracked new files.
- Figures untouched everywhere (PNG mtimes 2025-11-22, byte-identical across all four directories); thresholds 0.85/0.90 and margins [-1, -0.5, -0.25, -0.1, 0] pp unchanged; search-related passages byte-identical to the pre-apply snapshot (no comment-4 treatment).

## D5 minors and disposition

1. Compile exit codes (5×0) are process-level claims not re-executable under read-only review; on-disk evidence (mtime sequence, clean stdout, 0-error log) is fully consistent. Accepted as recorded evidence; the report also contains the verbatim re-runnable commands.
2. D3 verdicts had no standalone record file. Dispositioned: recorded in this document (section above).
3. Cosmetic count slip: the unexecuted promotion procedure said "seven" replaced outputs while naming six (`main.pdf` + 5 aux). Dispositioned: wording corrected to "six" in `docs/review_text_d/staleness_record.md` and `docs/review_text_d_plan.md` after the D5 review; nothing was executed against the old wording (promotion declined by the user).
