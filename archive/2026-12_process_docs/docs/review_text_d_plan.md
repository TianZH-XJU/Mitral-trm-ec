# Cycle D plan (C7 handoff)

Produced by the C7 next-plan subagent at the close of Cycle C. Status at handoff: cycles A (comments 1+2), B (comment 5), and C (comment 3) complete with all gates passed; comment 4 BLOCKED pending the user's original reviewer text.

Verification performed before planning:

1. **Clause found**: `paper/acl/main.tex:590` holds the single occurrence — "The first gate alone gives the same exact match on five of the six pairs at 4--7\% more calls." Recomputed from `results/review_e8_combined.csv` (gate0_only vs halting `calls_per_example`, 6 pairs): +3.59/+3.45/+4.14% (test s0/s1/s2), +6.08/+5.57/+6.78% (gen) → range **3.45–6.78%**; the "five of the six pairs" half is correct (test s2 differs, 96.800 vs 96.867). Primary source `runs/gate_exp/supp/e8_test_gen_baselines.json` exists; `review_e8_audit.json` passed=true (900 checks). The fix is fully evidence-backed and one line.
2. **No reviewer-response letter exists** anywhere — only `docs/REVIEW_RESPONSE_AUDIT_PLAN.md`, `_AMENDMENT_1.md`, `_AMENDMENT_2.md` (cycle-A/B audit records). Also: cycle C's `result_analysis.md`/`topic_review.md` were never persisted as files.
3. **Git status**: tracked-modified = `paper/acl/main.{aux,bbl,blg,log,out,pdf,tex}` + `references.bib` (user's pre-existing edits + C apply; bib unchanged by C); untracked = AGENTS.md in ~150 dirs plus all cycle artifacts.
4. **Staleness confirmed**: canonical `main.pdf` mtime 02:31:42 (599,225 B) vs `main.tex` 12:24:37; `review_text_c_applied/{main.tex,references.bib}` are byte-identical to canonical, so the applied PDF is the verified compile of the current canonical tex.
5. **Comment-4 wording confirmed** (`change_plan.md` §13, C-plan blockers); line 494/590 random-matching wording was explicitly dispositioned "no edit" (closed, not an open minor).

Standing prohibitions carry over unchanged: no model loading, no decoding or E8/E9 reruns (stored results are read-only inputs), no figure/TikZ/PNG edits, frozen thresholds (0.85/0.90) and margins (-0.5pp) untouched, preserve all uncommitted user working-tree edits, no overwrite of pre-existing outputs without need (new files and snapshots only), no commits, never compile inside `paper/acl/` itself (isolated candidate dirs; promotion is a byte-copy), comment 4 is never inferred or drafted.

## D0 — verified baseline and user asks (template step 0)

Re-confirm on disk before any work: `paper/acl/main.tex` SHA-256 `a9232621834d6586815a10039ad39df23a1e055e9da05df47504b0cb3255244a`; `references.bib` `aa8b6c528cf2c268d1c49c0e66ecaa09d2210e70acc3918500ac73865fdfc8a7` (both byte-identical to `paper/acl/review_text_c_applied/` copies); canonical `main.pdf` mtime predates `main.tex`; `main.tex:590` is the single "4--7\%" occurrence; git status matches the recorded set; `review_e8_audit.json` passed=true.

Then issue ONE `ask_user_question` call with both questions:

- **Q1 (comment 4 — blocked on user):** ask for the original verbatim text of reviewer comment 4 (free-text option). Context: comments 1, 2, 3, 5 are complete and verified (cycles A–C); comment 4's original text was never supplied; it must not be inferred or drafted; the program cannot close without it. Options: paste via Other; not available now — proceed with autonomous items.
- **Q2 (canonical PDF rebuild — blocked on user choice):** rebuild the canonical `paper/acl/main.pdf` from the updated `main.tex` this cycle? Tradeoff: the canonical `main.pdf` (the user's own 02:31 build) predates the cycle-C text corrections, so anyone opening it reads superseded claims, including the Geiping sentence comment 3 targeted; rebuilding overwrites a pre-existing user build artifact plus tracked aux outputs, mitigated by pre-promotion byte snapshots and full regenerability; otherwise the current verified PDF lives only in `paper/acl/review_text_c_applied/`. Options: rebuild with snapshots (recommended); keep canonical PDF as is. Recommendation: rebuild, sequenced after the D1 clause fix so one promotion covers both; default NO rebuild if unanswered/declined.

If comment-4 text arrives at D0: record it verbatim in `docs/review_text_d/comment4_user_text.md` (new file, no interpretation) and defer its treatment to Cycle E. Do not expand Cycle D. Until it arrives: comment 4 stays BLOCKED and D proceeds with the autonomous items.

## Priority 1 (autonomous) — D1/D2/D3/D4: fix the first-gate call-cost clause

- Scope: single line `main.tex:590` — replace "at 4--7\% more calls" with "at 3.45--6.78\% more calls"; nothing else in the sentence changes.
- Evidence: `results/review_e8_combined.csv` gate0_only vs halting `calls_per_example` over 6 pairs = +3.59/+3.45/+4.14% (test), +6.08/+5.57/+6.78% (gen); primary source `runs/gate_exp/supp/e8_test_gen_baselines.json`; audit `review_e8_audit.json` (900 checks, 0 failures). "Five of the six pairs" reconfirmed correct.
- Files touched: new candidate dir `paper/acl/review_text_d/` (copy of canonical inputs: main.tex, references.bib, acl.sty, acl_natbib.bst, figures/); `docs/review_text_d/main_pre_apply_snapshot.tex`; canonical `paper/acl/main.tex` (one hunk, at D4).
- Steps: D1 apply the one-line change only in the candidate copy. D2 compile candidate (pdflatex, bibtex, pdflatex ×2, extra pass if rerun warnings); write `paper/acl/review_text_d/compile_report.json` with exit codes, verbatim re-runnable commands (closes the C5 "exit codes not re-executable" minor), a DEFINED font-warning metric stating the grep pattern over `main.log` (closes the C5 metric-definition minor), page count (expect 12), 0 errors, 0 undefined refs/cites, hashes, and 4-figure SHA-256 identity. D3 two independent reviews, critical=0 and major=0 required: fact review recomputes the six ratios from the primary JSON and confirms no other claim moved; technical review checks LaTeX/labels/scope/no comment-4 content. Any major error returns to D1; D2/D3 repeat. D4 snapshot canonical `main.tex`, apply the single hunk, re-hash; manifest re-check: only `paper/acl/main.tex` may differ from `docs/review_e9_input_manifest_v2.json` expectations.
- Acceptance: diff canonical `main.tex` vs snapshot shows exactly one changed line; figures, bib, E8/E9 artifacts byte-identical; candidate compile 12 pages, 0 errors.

## Priority 2 (blocked on Q2, then autonomous) — D4: canonical PDF rebuild (only if user approves)

- Scope: promote the D2-verified candidate outputs (`main.pdf` + aux/bbl/blg/log/out) into `paper/acl/` by byte-copy; no compile in `paper/acl/` itself.
- Files touched: `paper/acl/main.pdf` and the five aux outputs (tracked-modified user artifacts — hence approval + snapshots); new `docs/review_text_d/pre_promotion_snapshots/` holding byte copies of the six replaced files, with SHA-256s and before/after hashes in new `docs/review_text_d/promotion_record.json`.
- Sequencing: strictly after the Priority-1 apply, so the promoted PDF contains the clause fix. (Pre-fix shortcut note: `review_text_c_applied/main.pdf` is already the verified compile of the current canonical tex; the clause fix supersedes it.)
- If declined/unanswered: canonical `main.pdf` stays untouched; write new `docs/review_text_d/staleness_record.md` stating the canonical PDF predates the C apply + clause fix and where the current verified PDF lives.
- Acceptance: promoted PDF = 12 pages, 0 errors; promotion record with before/after hashes; snapshots exist — or the staleness record exists.

## Priority 3 (autonomous) — D1: verify the Geiping venue claim (record-only)

- Scope: resolve whether `references.bib:601–609` "Advances in Neural Information Processing Systems, 2025" is correct; `geiping_reading_record.json` already records `venue_evidence_in_pdf=false`.
- Verification by the executing agent, in order: (1) arXiv abs page 2502.05171 Comments field; (2) NeurIPS 2025 proceedings at proceedings.neurips.cc (title search); (3) an author page. Record method, URLs, quotes, outcome in new `docs/review_text_d/geiping_venue_check.md`.
- Edit policy: NeurIPS 2025 confirmed → NO bib edit (the entry already says that). Not confirmable/contradicted → still NO edit (bib carries pre-existing user edits, hash-frozen); log the doubt and put the decision to the user at D7.
- Acceptance: record exists with cited sources; `references.bib` SHA-256 unchanged.

## Priority 4 (autonomous, optional) — D1: E9 manifest figure-entries nuance

- Scope: C5 minor — `docs/review_e9_input_manifest_v2.json` (125 files) lists no figures. D0 verifies figures were not E9 statistical inputs (expected: E9 consumed per-sample JSONL/summaries; figures are compile assets). If confirmed, create NEW `docs/review_e9_input_manifest_v3.json` (never modify v1/v2) adding an explicit audited non-input figure-assets section using the four figure SHA-256s from the C compile report.
- Acceptance: v1/v2 hashes unchanged; every v3 claim checks against disk.

## Priority 5 (autonomous) — D1 draft / D5 finalize: consolidated reviewer-response map

- Verified: NO response letter exists; only `docs/REVIEW_RESPONSE_AUDIT_PLAN.md`, `_AMENDMENT_1.md`, `_AMENDMENT_2.md` (cycle-A/B audit records).
- Scope: create new `docs/review_response_consolidated.md`: one row per comment → cycle → changes → evidence files: 1+2 → A (`scripts/audit_e8_review.py`; `review_e8_audit.json` 900/0; `results/review_e8_combined.csv/.md` 60 rows); 5 → B (`scripts/review_e9_audit.py`; `review_e9_audit.json` 818/0; `results/review_e9_combined.csv/.md` 51 rows; manifest v2; resource gates); 3 → C (`geiping_reading_record.json`, `change_plan.md`, 11 applied lines at 35,52,71,466,471,565,574,590,694,696,705, `review_text_c_applied/compile_report.json` 12pp/0err) plus the D clause fix; 4 → pending user text, no substance.
- Wording guards: `main.tex:52` is a correction of an existing citation's claim, never a "citation addition" (C5 minor); the comment-4 row contains no drafted content; every claim points to an on-disk artifact.
- Acceptance: D3 review covers the doc; D5 re-verifies each pointer.

## D5 / D6 — analysis and topic-deviation review (autonomous; persist this time)

D5: write `docs/review_text_d/result_analysis.md` — item-by-item disposition, clause-fix numeric verification, venue outcome, manifest v3, promotion or documented staleness, D0 answers received. D6: write `docs/review_text_d/topic_review.md` — verify only authorized changes; figures/TikZ untouched; thresholds/margins unchanged; no model/decode/E8/E9 reruns; canonical tex diff = exactly one line; bib unchanged; user edits preserved; comment-4 content absent; no deletions. PASS (critical=0/major=0) proceeds to D7. Note: cycle C's `result_analysis.md`/`topic_review.md` were specified but never persisted; D persists its own and records that gap without backfilling invented content.

## Cleanup — explicitly none

AGENTS.md files (untracked, ~150 directories including `reference/` third-party trees) and all untracked review artifacts are left untouched: they are user/scaffolding material and cycle evidence; deletion risks user material and serves no need. No deletions occur in Cycle D.

## Blocked vs autonomous

- Blocked on user input: comment-4 text (hard block, never inferred/drafted; Q1); canonical PDF rebuild choice (Q2; execution autonomous once decided; default no-overwrite).
- Autonomous regardless of answers: clause fix (P1), venue verification (P3), manifest v3 (P4), consolidated map (P5), D5/D6 records; P2 promotion runs only on an affirmative Q2.

## Do first

Issue the D0 ask bundle (Q1 + Q2) and, in the same sitting, start the Priority-1 clause fix. Justification: comment 4 is the only unresolved blocker of the five-comment program and of the durable goal — every cycle that fails to ask wastes a cycle of waiting, and the answer shapes Cycle E; the clause fix is the highest-value autonomous item (a one-line, fully evidence-backed factual correction in the canonical paper) whose D4 apply must precede any approved PDF promotion so one promotion covers both.

## D7 — next plan

Plan Cycle E: comment-4 verbatim handling under the full 0–7 template if text arrived; else continue the blocked record; either way carry the durable-goal closure checklist (all five comments finished and verified) and any residual minors with evidence pointers.
