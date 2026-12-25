# Cycle C plan — Geiping reading gate and reviewed paper-text corrections

Status: approved B7 handoff for Cycle C. This plan governs comment 3, the already-established text findings, and comment 4 only after the user supplies its original text. It does not authorize model loading, decoding, threshold or margin changes, result tuning, figure edits, or overwriting existing outputs.

## Verified Cycle B baseline

- `runs/gate_exp/supp/review_e9_audit.json`: `passed=true`, 818 checks, 0 failures, 51 case rows; SHA-256 `f66ce582a9ed3b348d8e0fcafe08bf375a87efecc97d19d644666fc042a6b1a2`.
- `paper/acl/main.tex` SHA-256 remains the frozen value `d1a6ae5a8546dcda6a4d44c7fb3dcfd5c632fa2c3f4b7ba7a92ca258b6c0d83f`.
- `paper/acl/references.bib` current SHA-256 `aa8b6c528cf2c268d1c49c0e66ecaa09d2210e70acc3918500ac73865fdfc8a7`.
- `geiping2025recurrent` appears once in `references.bib` and is cited once at `main.tex:52`.
- Comment 4 remains BLOCKED pending the user's original reviewer text.

## C0.0 — persist B4 monitor evidence

Create exclusively `runs/gate_exp/supp/review_e9_b4_rss_monitor.json`.

Record the main-session RSS sampling method, interval, observed samples, duration, peak RSS if recoverable from the session record, pointer to `review_e9_audit.json`, audit code SHA-256 `bfb4577482226ab3c6a5fef7e9fb4ab40d4617eccefcbb39ba873b25cc909414`, and `evidence_status`. Do not reconstruct or invent numbers. If a value is not recoverable, mark it unavailable.

Known session monitor record: the audit process was sampled every five seconds; it stayed alive for roughly 75–80 seconds and the observed peak was `321.79 MiB`. The first monitor attempt used an MSYS PID and failed with `NoSuchProcess`; it did not affect the audit.

## C0.1 — Geiping original reading gate

Hard gate: no canonical `main.tex` edit until this step closes.

Download `Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach`, arXiv 2502.05171. Expected latest version is v2, dated 2025-02-17; v1 is 2025-02-07. Try `https://arxiv.org/pdf/2502.05171v2`, then v1, then the arXiv source tarball if needed. Record redirects actually followed.

Create exclusively under `docs/review_text_c/`:

- `geiping_2502.05171v2.pdf` (or the actual version)
- `geiping_reading_record.json`
- optional `.md` reading notes

The record must contain canonical URL, PDF URL, version, version date, SHA-256, byte size, page count, full section list, algorithms/pseudocode locations, and verbatim quotes with page/section for:

1. whether exit or adaptive-depth behavior is zero-shot;
2. whether depth varies per token, per sequence, or both;
3. whether exits are adaptive/data-dependent rather than a fixed budget;
4. the exact adjacent-iteration exit criterion (search results are not evidence);
5. test-time recursion and compute scaling claims and key figures;
6. author list/order and venue evidence.

Every attribute of the current `main.tex:52` sentence must be backed by a quote and page, or marked unsupported and scheduled for rewording in C1.

## C1 — reference decision and unified change plan

Create exclusively `docs/review_text_c/change_plan.md`. No canonical file is edited yet.

### C1.1 Geiping reference

The existing `geiping2025recurrent` entry is sufficient unless C0 finds an author or metadata error. Do not add a duplicate key. Attribute to Geiping only what C0 verified; if per-token exits are unsupported, drop that attribution and place per-token behavior on the TRACER side of the contrast.

### C1.2 Text items

Each item needs current line, exact proposed replacement, and evidence pointer.

1. `main.tex:52`: Geiping distinction per C0.
2. `main.tex:35`: replace “at most one example” with the verified maximum: `em_vs_alpha1=0.02083333333333337`, i.e. +2.0833 pp = 4/192 examples, from `stage2_gru_s1_GA_oseed1.json`; 11 runs exceed one example. Do not turn the existing median claim into a new unverified maximum claim.
3. `main.tex:71`: do not describe outer per-seed policies and the single transfer chain as one continuous confirmed policy chain. Outer stored labels are s0 DE, s1 GA, s2 DE; s0/s2 ties are unresolved and selected genotypes were not stored. All nine targets received the GRU-s0 GA genotype.
4. `main.tex:694`: correct the s0 tie count and algorithms (seven: DE o0/o1/o2, GA o0/o2, MGA o0/o1), remove the false “DE is the best outer-fold algorithm” comparison, and reconcile “GA carried forward” with stored labels.
5. `main.tex:705`: do not link the s2-DE outer result to the GRU-s0 GA transfer policy. The nine targets share one GA with each other.
6. `main.tex:574` (`tab:testgen` caption): margin 0 is 4 non-inferior, 1 worse (gen s0), 1 inconclusive (gen s1), not “all except gen s0”.
7. `main.tex:466` and `:696`: dev history is incomplete and historically consumed; do not claim evaluated once/fresh/untouched. Official test/gen wording may stand only if it does not imply they remained untouched afterward.
8. `main.tex:494` and `:590`: random policies are stop-rate matched on training examples, not exact iso-call controls; verify wording and edit only if it overstates.
9. `main.tex:590`: stored evidence supports per-example outcome agreement, not token-sequence identity; reword margin-gate reproduction accordingly.
10. `main.tex:471`, `:565`: qualify blanket group-cluster bootstrap wording because transfer is example-unit and outer endpoints are stored; tighten zero-width wording to exact-match outcome agreement. Do not edit `e9_stats_sensitivity.json`.

### C1.3 Comment 4

Remain explicitly BLOCKED. Do not draft, infer, or reserve content.

## C2 — isolated candidate compilation

Create `paper/acl/review_text_c/` and copy the current working-tree paper inputs there. Apply C1 changes only to the copy. Run `pdflatex`, `bibtex`, then `pdflatex` twice. Never compile in `paper/acl/` itself.

Write `compile_report.json` with exit codes, undefined-reference/citation counts, page count, warnings, tool versions, timestamps, and hashes. Verify all original figures and the inline `fig:framework` TikZ block remain byte-identical.

## C3 — independent reviews

Two independent reviewers must return critical=0 and major=0:

- fact review against B4/amendment/C0 evidence;
- technical review of LaTeX, captions, labels, scope, anonymity, and absence of comment-4 content.

Any major error returns to C1, then C2/C3 repeat.

## C4 — verified canonical application

Before applying, create `docs/review_text_c/main_pre_apply_snapshot.tex` and `references_pre_apply_snapshot.bib` and confirm the baseline hashes. Apply only approved hunks to the canonical files, preserving pre-existing uncommitted user edits. Compile fresh copies in `paper/acl/review_text_c_applied/` and record a new compile report and canonical hashes. Re-hash all other manifest inputs; only the approved files may change.

## C5 — result analysis

Create `docs/review_text_c/result_analysis.md`: hunk-by-hunk disposition, numeric verification, figure/TikZ identity, git-diff scope, compile metrics, and comment-4 blocked status.

## C6 — topic-deviation review

Create `docs/review_text_c/topic_review.md`. Verify only authorized text changed; figures, thresholds, results, models, B artifacts, and comment 4 remain untouched; user edits are preserved. PASS proceeds to C7.

## C7 — next plan

Plan Cycle D: comment 4 after user text, canonical PDF rebuild decision, optional versioned E9 supplement correction, reviewer-response consolidation, and triage of nonblocking minors.

## Exact blockers

1. Comment 4 is blocked pending the user's original text.
2. If arXiv is unreachable, canonical text edits remain blocked; stop and ask rather than proceed from secondary sources.
3. Comment 3 decisions that require the reviewer's exact wording stop for the user rather than infer it.
4. Standing prohibitions: no figure/TikZ/PNG edits; no threshold, margin, or result tuning; no model/decode/E8/E9 rerun; no overwrite; no touching canonical `main.pdf` or auxiliary outputs.
