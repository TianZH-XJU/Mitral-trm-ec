# Cycle E result analysis (E5 record)

Independent E5 reviewer: `e5-result-analysis` (read-only; all hashes, diffs, log counts, and git state recomputed from primary evidence). Verdict: **PASS E6**. Counts: critical 0 / major 0 / minor 2 (dispositioned below). Scope: all Cycle E deliverables per `docs/review_text_e_plan.md` (comment 4: keep evolutionary search as a secondary finding; focus on early halting and latent dynamics).

## Deliverables and their verified state

1. **E0**: baseline verified; user decision Q1 = KEEP the current title (retitle declined; edit E1a not applied).
2. **E1/E4 canonical apply**: `paper/acl/main.tex` = `6405577c4b673ba8fea448a46c7425834a0e89d134f51b6db39130c2c78f9bed`, byte-identical to the E3-reviewed candidate; differs from the pre-apply snapshot `docs/review_text_e/main_pre_apply_snapshot.tex` (`28f0338ed3005ffedc809ec30d0144e34dac0bb843f6c4772a1854050fa5cc6f`) at exactly 8 hunks / 16 changed lines: 43c43 ("As a secondary probe,"), 45c45 ("A secondary component searches…"), 461c461 (two primary questions + secondary probe), 494c494 ("the last a secondary study"), 499c499 ("closes with the secondary search"), 591a592-593 + 696-697d697 (dev-set paragraph relocated into `sec:res-halt`, "Finally,"→"Separately," only), 707c707 ("as a secondary probe"). Title line 27 unchanged; 714 lines.
3. **Comment-4 satisfaction** (E5 check C): every introduction of the search labels it secondary (9 mentions at lines 35, 43, 45, 461, 494, 499, 634, 705, 707); early halting and latent dynamics lead in the abstract, component list, questions, and conclusion; no co-primary residue ("third component"/"three questions" absent); all search results still fully reported (tab:opt5 L641, tab:alpha_confirm L661, tab:trans L678, search-region prose byte-identical to the snapshot).
4. **No factual change**: numeric tokens and citation key sets identical old→new on every edited line; whole-file token multiset equal; Cycle-C locked lines (35, 52, 590, 705) byte-identical; the L694 transfer paragraph byte-preserved (moved to 696 by the relocation, as planned).
5. **E2 compile evidence**: 5 steps all exit 0 (extra pass for a pass-4 rerun warning); 12 pages, 601,641 bytes, PDF `d4f19662a96b8ca919c6be1d61717e4ff3e97acb70698da2aa15cfcb0e178431`; 0 errors, 0 LaTeX warnings, 1 overfull, 16 underfull (the only delta vs Cycle D: +2 cosmetic `Underfull \vbox` page-building warnings from the relocation reflow; all hbox warnings byte-identical), 71 font warnings, clean blg; bbl byte-identical to Cycle D's `fb5c0a11…` (edits touch no citations); all compile_report.json hashes reproduced.
6. **E3 verdicts**: fact review PASS E4 (0 critical/0 major/3 minors: pass-4 log overwritten by the extra pass — end state verified; the dev-vs-training-fold call-ratio evidence spans two files, both checked and agreeing; title retains "Evolutionary Refinement" per the user's explicit decision). Technical review PASS E4 (0/0/4 minors: +2 vbox underfull; pre-existing double blanks at 278/359/456/568 untouched; ordinal-asymmetry wording nit at line 43 vs 461 — pre-existing; "secondary" terminology varies (probe/component/study/search/result) but consistently demoting).
7. **Manifest**: v3 sweep after apply — exactly `paper/acl/main.tex` differs (audit-time `d1a6ae5a…` → `6405577c…`), 0 missing; no other file newly differs.
8. **Git/scope**: HEAD `bc2dadf`, no commits, 0 staged; tracked-modified = the same 8 `paper/acl/` files (user's 02:29–02:31 edits + our applies); figures byte-identical across all four `figures/` dirs; thresholds 0.85/0.90 and NI margins unchanged; `references.bib` unchanged (`aa8b6c52…`); canonical `main.pdf` remains the user's untouched 02:31 build.

## E5 minors and disposition

1. Stale header hash in `docs/review_response_consolidated.md` (line 3 said canonical "current SHA-256 `28f0338e…`" after the E4 apply made it `6405577c…`). Dispositioned: header refreshed to `6405577c…` with this record's persistence.
2. The comment-4 row's Evidence line listed `docs/review_text_e/result_analysis.md` and `topic_review.md` before they existed. Dispositioned: this file now exists; `topic_review.md` is persisted immediately after the E6 review passes; the row's cycle line already marked E5/E6 as "persisted … as they complete".

## Residuals accepted by decision

- The title still names "Evolutionary Refinement" (user's explicit Q1 decision to keep it).
- Two extra cosmetic `Underfull \vbox` warnings (page-stable at 12 pages; no float breakage).
- Pre-existing double blank lines (278/359/456/568) and the line-43 "second question" ordinal phrasing — both pre-date Cycle E, untouched.
