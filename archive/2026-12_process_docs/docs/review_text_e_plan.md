# Cycle E plan (D7 handoff) — comment 4: evolutionary search as a secondary finding

Produced by the D7 next-plan subagent at the close of Cycle D. Status at handoff: comments 1+2 (A), 5 (B), 3 (C), housekeeping D complete; canonical `paper/acl/main.tex` SHA-256 `28f0338e…` (12 pp verified compile in `paper/acl/review_text_d/`); canonical PDF stale per user decision. Comment 4 is the only open item; verbatim text in `docs/review_text_d/comment4_user_text.md` (never expanded or paraphrased).

## Verification performed before planning (read-only)

1. **Already demoted (C-approved/locked — untouched)**: L35 "a secondary negative result"; L45 "a secondary result"; L632 "Step-Size Search: A Secondary Result"; L694 factual paragraph; L705 "As a secondary result, evolutionary search changes little…".
2. **Still foregrounded**: L27 title ("…and Evolutionary Refinement…", third TRACER pillar); L43 "raises a second question"; L45 "third component"; L461 "Three questions share one setup…"; L494 "four studies" (search = 4th co-equal); L499 "answers the three questions in order"; L707 co-equal tri-verb. Also L696: the dev-set **halting** confirmation paragraph sits at the end of `sec:res-search`.
3. **Evidence on gains** (re-confirmed on disk): `runs/gate_exp/stage2/optimizer_summary.json` — 45 searches, budget 336 all, median +0.52pp = exactly one of 192 inner examples, means +0.41–0.81pp, win 67–89%, convergence within 62–129 evals, zero gain for s0_RS/s0_sepCMA; `runs/gate_exp/stage2/alpha_confirm.json` — outer NI at −0.5pp only s2 (LCB −0.469pp), s0 misses by 0.019pp, s1 −1.357pp, none significantly worse; transfer 4/9 NI (L694); caps: baseline seed spread 2.4pp, ±0.52pp resolution floor. The reviewer's "quite small" matches the evidence; reframing keeps these numbers exactly — no overclaim, no underclaim.
4. **Page situation**: canonical tex → 12 pp/0 errors (D candidate). SRW long papers: 8 pages content + unlimited references. Pre-C 11-pp PDF had Limitations + References header on page 8; whether C+D additions kept content inside page 8 in the 12-pp compile is unverified. Consequence: **E1 must be net-length-neutral**; E2 flags any page change; the limit question goes to the user at E7.

## Decision: reframe; do not condense or reorder sections

Adopted: (a) rewrite framing sentences (title, intro, exp/results intros, design label, conclusion coda) so halting + latent dynamics read as the two primary contributions and the search as an explicitly secondary probe; (b) relocate the L696 dev-set halting paragraph into `sec:res-halt` — the only edit that adds halting prominence without new experiments; (c) NO condensing of `sec:res-search`, NO appendix moves, NO section reordering. Justification: the reviewer said KEEP as secondary, not remove; `sec:res-search` already sits last among the four studies; its prose is C-fact-locked (L694) and compression risks regressing evidence-precision; `tab:opt5`/`tab:alpha_confirm`/`tab:trans` must stay, so condensing saves little; length-neutral edits protect the tight 8-page content window.

## E0 — baseline verification, reads, one user ask

- Reconfirm on disk: canonical `main.tex` SHA-256 `28f0338ed3005ffedc809ec30d0144e34dac0bb843f6c4772a1854050fa5cc6f`; `references.bib` `aa8b6c528cf2c268d1c49c0e66ecaa09d2210e70acc3918500ac73865fdfc8a7`; `acl.sty` `19dfeddc…`; `acl_natbib.bst` `6fbb3062…`; D candidate dir intact; git status matches the recorded set; `review_e8_audit.json` (900/0) and `review_e9_audit.json` (818/0) passed=true; 4 figure PNG hashes match `docs/review_e9_input_manifest_v3.json`.
- Re-read: `comment4_user_text.md`; `main.tex` L27, 35, 43, 45, 461, 494, 499, 632, 694, 696, 698–707; `docs/review_response_consolidated.md`; `docs/review_text_d/staleness_record.md`. No new downloads expected.
- ONE `ask_user_question` (blocking): **Q1 title** — (a) retitle to "TRACER: Token-level Recursive Analysis, Control, and Early-exit Refinement for Sequence Models" (recommended; removes the search from the paper's name, preserves the TRACER letter mapping, strongest reviewer-aligned signal; figure panel (c) keeps its "Evolutionary Step-Size Control and Transfer" title because figures are frozen — acceptable); (b) keep the current title (framing-sentence edits only); (c) Other. Do NOT re-ask the canonical-PDF rebuild here: declined at D, belongs to E7.

## E1 — edit set (candidate copy only; each edit length-neutral; C-approved L35/694/705 not edited; L696 moves with a connective-only change)

- **E1a** L27 title [only if Q1=a]: "…and Evolutionary Refinement for Sequence Models" → "…and Early-exit Refinement for Sequence Models". Evidence: comment 4 + existing secondary labels.
- **E1b** L43: "This contrast raises a second question: …" → keep the latent-dynamics narrative primary; recast the search as "a secondary probe" motivated by that contrast; citations and the frozen-policy-transfer sentence stay.
- **E1c** L45: keep the halting and latent components leading; recast "Its third component, a secondary result, searches…" so the search reads as an appended secondary probe; keep "336 evaluations" and "gains that mostly do not survive held-out confirmation" verbatim; NI-citation sentence unchanged.
- **E1d** L461: "Three questions share one setup…" → two primary questions (are the extra steps really executed; what do they change in the latent state) plus a secondary search probe of the fixed update rule.
- **E1e** L494: label the search "a secondary study" in the four-study sentence (phrase insert; protocol content unchanged).
- **E1f** L499: mirror E1d — two primary answers, "closes with the secondary search"; keep "Every claim is backed by a table or figure…".
- **E1g** relocate the L696 dev-set paragraph to end of `sec:res-halt` prose (after the L590 `tab:testgen` paragraph, before the `tab:wall` float): byte-identical except leading "Finally," → "Separately,". Evidence: `runs/gate_exp/supp/e4_dev_confirmation.json` (ΔEM −0.10/−0.07/+0.20pp; none meets −0.1pp or tighter).
- **E1h** L707: mark the search clause explicitly secondary (e.g., "and—as a secondary probe—tests how far a tuned update travels"); halting/latent clauses lead.
- **Deliberate no-ops** (log with reasons): L35, L632, L705, L694 (already secondary-labeled or C-locked); method Step-size policy paragraph (reproducibility, not emphasis); Limitations L710 (scope honesty); framework prose ~L456 (describes the frozen figure).
- **Out of scope (explicit)**: no figure/TikZ/PNG edits; no new experiments, model loading, decoding, E8/E9 reruns; no deletion or numeric change of `tab:opt5`/`tab:alpha_confirm`/`tab:trans` or any result; frozen thresholds 0.85/0.90 and NI margins untouched; no bib edits; no appendix moves; no reordering beyond E1g; no condensing; no commits; canonical PDF untouched (E7 question).
- **Fallback**: if E2 shows a page change (≠12) or float breakage from E1g, revert E1g verbatim and keep the framing edits — they alone satisfy comment 4.

## E2 — candidate compile (same procedure as C/D)

- New dir `paper/acl/review_text_e/`: byte-copy canonical `main.tex`, `references.bib`, `acl.sty`, `acl_natbib.bst`, `figures/` (4 PNGs); apply E1 edits to the candidate `main.tex` only; never compile inside `paper/acl/`.
- pdflatex → bibtex → pdflatex ×2 (+ extra pass on rerun warning); exit codes captured from the shell.
- Write `compile_report.json`: verbatim re-runnable commands; DEFINED font-warning grep metric; pages (expect 12 — ANY change is a flag to investigate, not auto-pass); 0 errors; 0 LaTeX warnings; 0 undefined refs/cites; overfull/underfull counts; SHA-256 of tex/bib/sty/bst/pdf/aux/bbl; 4-figure SHA-256 identity vs manifest v3.

## E3 — fact + technical review (gate: critical=0, major=0)

- Fact review: every reframed claim vs stored evidence (`optimizer_summary.json`, `alpha_confirm.json`, transfer files, `e4_dev_confirmation.json`, `e5_stepsize_diagnostics.json`); relocated paragraph vs C-approved wording (connective-only difference); no other numeric claim moved; retitled title still expands TRACER; no overclaim/underclaim of gains; C-locked L35/694/705 byte-unchanged.
- Technical review: LaTeX health; cross-refs resolve; float placement after relocation; ordering coherence (`sec:res-halt` ends with dev-set confirmation; `sec:res-search` ends with transfer); diff = exactly the planned hunks; figures/bib byte-identical; page-count stability.
- Any critical/major → return to E1; repeat E2/E3.

## E4 — snapshot + verified apply

- Write `docs/review_text_e/main_pre_apply_snapshot.tex` (byte copy of canonical pre-apply); apply the E3-passed hunks to canonical `paper/acl/main.tex`; record the new SHA-256.
- Manifest re-check vs `docs/review_e9_input_manifest_v3.json`: exactly `paper/acl/main.tex` may differ (it already differs from the manifest's audit-time hash because of the C/D applies — expected); NO other file may newly differ; bib, figures, E8/E9 artifacts byte-identical; user's uncommitted edits preserved; no commits.

## E5 — result analysis + response-row update (persist)

- Write `docs/review_text_e/result_analysis.md`: item-by-item disposition of E1a–E1h with evidence pointers; compile-report hash reproduction; page-count record; Q1 answer and consequence.
- Only after E3/E4 pass, update the comment-4 row in `docs/review_response_consolidated.md`: cycle E complete; changes = framing edits (+ conditional retitle) + dev-set paragraph relocation; evidence = this cycle's `compile_report.json` + `optimizer_summary.json`, `alpha_confirm.json`, `e4_dev_confirmation.json`; every claim points to on-disk artifacts. Until then the row stays PENDING.

## E6 — topic-deviation review (persist)

- Write `docs/review_text_e/topic_review.md`: only authorized changes; figures/TikZ untouched; thresholds/margins unchanged; no model/decode/E8/E9 reruns; canonical diff = exactly the planned hunks; bib unchanged; user edits preserved; no content beyond comment-4 scope (no Figure-1 simplification, no promised experiments); no deletions; C-locks intact (L696 content preserved modulo connective + location). PASS (critical=0/major=0) → E7.

## E7 — next plan: durable-goal closure

- Closure checklist, each comment audited against on-disk evidence: 1+2 → A (`review_e8_audit.json` 900/0; `results/review_e8_combined.csv` 60 rows; `tab:testgen`); 5 → B (`review_e9_audit.json` 818/0; `review_e9_combined.csv` 51 rows; margin sensitivity L471); 3 → C (Geiping reading record; 11 approved lines; applied compile 12pp/0err); 4 → E (this cycle); housekeeping → D (clause fix 3.45–6.78%; venue check; manifest v3; staleness record).
- Two user decisions: (a) commit or remain working-tree-only (no commits so far by standing instruction; committing is the user's call); (b) canonical PDF rebuild — declined once at D, re-ask once now that E4 made it staler; either byte-promote with `pre_promotion_snapshots/` + `promotion_record.json`, or extend the staleness record naming `paper/acl/review_text_e/main.pdf` as the current verified compile.
- Surface the SRW 8-page-content-limit finding and the unverified page-8/9 content boundary of the 12-pp compile as a submission-strategy question (fixing it would mean condensing, out of program scope).
- If all five comments verify complete, close the durable goal; otherwise record residuals with evidence pointers.
