# Plan E7 — durable-goal closure (Cycle E close-out)

Produced by the E7 next-plan subagent. Pre-verified read-only at drafting time: canonical `paper/acl/main.tex` = `6405577c…f9bed` (57,102 B); canonical `paper/acl/main.pdf` = the user's 02:31:42 build (599,225 B, stale); current verified compile `paper/acl/review_text_e/main.pdf` = `d4f19662…178431` (601,641 B, 12 pp, 0 errors); git HEAD `bc2dadf`, 0 program commits, 0 staged, tracked-modified = the 8 known `paper/acl/` files, user's uncommitted edits intact, program artifacts untracked.

## 1. Closure checklist — each comment vs. on-disk evidence

1. **Comment 1 (official test/gen eval) — Cycle A:** `runs/gate_exp/supp/review_e8_audit.json` (passed=true, n_checks=900, 0 failed); `results/review_e8_combined.csv` (60 data rows; `.md` twin present); 6 per-sample JSONLs `e8_test_gen_baselines_per_sample_{test,gen}_s{0,1,2}.jsonl` + summary JSON; `scripts/audit_e8_review.py` + `tests/test_audit_e8_review.py`; paper: `tab:testgen` (L575), discussion (L590), unseal statement (L466); cycle records `docs/REVIEW_RESPONSE_AUDIT_PLAN.md` + `_AMENDMENT_1/2.md`.
2. **Comment 2 (e1 comparison + simple halting baselines) — Cycle A:** same E8 evidence; forced-e1, training-stop-rate-matched random, single-gate, entropy/margin baselines in the L590 prose (incl. the 3.45–6.78% first-gate clause); numeric verification chain `paper/acl/review_text_d/compile_report.json` + `docs/review_text_d/result_analysis.md`.
3. **Comment 5 (zero-width CIs + NI margin) — Cycle B:** `runs/gate_exp/supp/review_e9_audit.json` (passed=true, n_checks=818, 0 failed); `results/review_e9_combined.csv` (51 data rows); manifests `docs/review_e9_input_manifest_v2.json` + `_v3.json` (125 entries each); `scripts/review_e9_audit.py`, `tests/test_review_e9_audit.py`, `scripts/review_e9_resource_gate.py`, `runs/gate_exp/supp/review_e9_resource_gate_v3.json`; paper: L565 zero-width explanation with 1.16% bound, L543 caption note, L471 sensitivity paragraph; records `docs/review_e9_plan.md` + `_amendment_1.md`.
4. **Comment 3 (novelty vs Geiping et al. 2025) — Cycle C:** `docs/review_text_c/` complete (PDF `96f45436…`, TXT `78b4b2d0…`, reading record, change plan, pre-apply tex+bib snapshots); L52 related-work sentence (shared block / randomly sampled depths / zero-shot exits at KL < 5×10⁻⁴; `geiping2025recurrent`, bib L601); the 11 approved lines; applied compile `paper/acl/review_text_c_applied/` (12 pp/0 err). Recorded gap (accepted): C5/C6 verdicts session-held, never persisted as files — documented in `docs/review_text_d_plan.md`; verdict summary carried in the response map.
5. **Comment 4 (search as secondary finding) — Cycle E:** `docs/review_text_e/` complete (snapshot `28f0338e…`, `result_analysis.md` E5 PASS E6 0/0/2, `topic_review.md` E6 PASS E7 0/0/0); `paper/acl/review_text_e/` 16-file candidate (12 pp, 601,641 B, 0 errors; candidate tex = canonical; bib unchanged); title unchanged (user Q1 decision); verbatim receipt `docs/review_text_d/comment4_user_text.md`; gain-claim data `runs/gate_exp/stage2/{optimizer_summary,alpha_confirm}.json`.
6. **Cycle D housekeeping:** L590 clause fix; `geiping_venue_check.md` (no bib edit); manifest v3; `staleness_record.md` (names the D compile — superseded by E, resolved by decision b); D5/D6 records; consolidated map (§5).

**Closure rule:** re-audit each pointer against disk, record decisions (a)+(b), then close the durable goal; on any failure, record the residual with pointers instead of closing.

## 2. Two user decisions at closure

**(a) Commit vs working-tree-only.** No commits so far (standing instruction). Entanglement: `main.tex` mixes the user's own 02:29 edits with the C/D/E applies; `references.bib`'s tracked modification is the user's own; `main.aux/bbl/blg/log/out/pdf` are the user's stale 02:31 build outputs; all program artifacts are untracked new files. Options: (1) no commit — default; (2) one closure commit of everything (mixes user edits with program applies in history); (3) commit only program-created untracked files, leaving the 8 modified files uncommitted (committed docs then reference an uncommitted tex state); (4) split via the snapshot chain (user edits = HEAD → C snapshot; program applies = C→D→E snapshot diffs) — byte-reconstructible, hunk-level staging, highest effort. Exclude pre-existing untracked clutter (AGENTS.md set, `_backup/`, …); never stage the user's own edits without explicit consent.

**(b) Canonical PDF rebuild (declined at D0; re-ask once, three text cycles staler now).** Options: (1) byte-promote `paper/acl/review_text_e/{main.pdf,main.aux,main.bbl,main.blg,main.log,main.out}` into `paper/acl/` after pre-promotion byte snapshots of the six replaced files, plus `promotion_record.json`; canonical PDF then equals the verified 12-pp compile; (2) keep stale; write `docs/review_text_e/staleness_record.md` naming `review_text_e/main.pdf` (`d4f19662…`) as the current verified compile, superseding the D pointer. Never compile inside `paper/acl/` itself.

## 3. SRW 8-content-pages finding (submission strategy — OUT of program scope)

Verified by text-only extraction: E compile = 12 pp; Conclusion starts p8; its last ~4 short paragraphs spill onto p9's left column (~0.4 column, ends "…adding depth."); Limitations fills the rest of that column; References top p9's right column; pages 10–12 are references only. Pre-C canonical build (11 pp): Conclusion ended on p8. So the comment-1/2/5 treatment pushed content past the page-8 boundary. **As compiled, content exceeds the SRW long-paper limit (8 content pages + unlimited references) by ~0.4 column if Limitations is excluded (usual ACL-family policy), or ~1 column if it counts.** Submission-time question (condense ~0.5–1 column / accept / venue choice) — explicitly out of the revision program's scope; fixing it now would mean text edits that invalidate the audited `6405577c…` state. Same question flags: the compile carries review-mode margin line numbers (camera-ready switch is a submission-time matter).

## 4. Residual minors inventory (all cycles)

- A3 audit-gate corrections: dispositioned in AMENDMENT_1/2; final audits 900/0 and 818/0. **CLOSED.**
- Random halting is training-stop-rate matched, not test/gen iso-call: respected in L590 wording. **CLOSED.**
- C3 flag ("4–7%" imprecise): fixed in Cycle D. **CLOSED.**
- C5/C6 verdict records never persisted: gap recorded; not backfilled by design. **ACCEPTED-AS-RECORDED.**
- D3 technical minors (3): dispositioned in the D5 record. **CLOSED.**
- D5 minors (3): dispositioned; "seven→six" wording corrected. **CLOSED.**
- Canonical PDF staleness: declined at D0 → decision (b). **OPEN → decision (b).**
- E3 fact minors (3): dispositioned in the E5 record. **CLOSED.**
- E3 technical minors (4): cosmetic/pre-existing. **ACCEPTED.**
- E5 minors (2): map header hash refreshed; evidence pointers now exist. **CLOSED.**
- Title still names "Evolutionary Refinement": explicit user Q1 decision. **OPEN-BY-DECISION (no action).**
- Reviewer's Figure-1 remark: out of scope per standing instruction; recorded in the map. **OPEN-BY-DECISION (no action).**
- Compile cosmetics: 1 overfull, 16 underfull (2 extra \vbox), 71 font warnings; page-stable 12 pp. **ACCEPTED.**
- Staleness-record "current verified compile" pointer names the D compile: superseded by E. **OPEN → decision (b) + §5.**

## 5. `docs/review_response_consolidated.md` — one conditional update

Verified accurate now (header hash `6405577c…`; all five rows complete; pointers exist; counts match). The ONE update needed at closure, per decision (b): under (b)2, repoint the Cycle-D line "the current verified compile is `paper/acl/review_text_d/main.pdf`" to `paper/acl/review_text_e/main.pdf` (`d4f19662…`); under (b)1, append a closure line (canonical PDF rebuilt from the E candidate, `promotion_record.json` pointer, new canonical hash). No other edits.

## 6. What NOT to do at closure

- No new experiments, model loading, decodes, or E8/E9 reruns; frozen thresholds 0.85/0.90 and NI margins untouched.
- No figure/TikZ/PNG changes; the Figure-1 remark stays out of scope.
- No further text edits to `main.tex`/`references.bib` — `6405577c…`/`aa8b6c52…` is the audited state.
- No commits without the user's explicit decision (a); no staging of the user's own edits without consent; no history surgery.
- No canonical-PDF rebuild outside decision (b)'s two options; never compile inside `paper/acl/`.
- Do not open/render PDF or PNG binaries; text extraction only.
- Do not close the goal before every §1 item is re-audited against disk and both decisions recorded; on any failure, record residuals with pointers instead.
- Do not drop or rewrite any §4 residual.

Sequence: re-audit §1 → ask decisions (a) + (b) + the SRW question → apply the §5 update (if any) → persist the decision record (`promotion_record.json` or the e-staleness record) → close the durable goal.
