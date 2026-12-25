# Consolidated reviewer-response map (five comments)

Status record: maps each of the five reviewer comments to the work cycle that addressed it, the changes made, and the on-disk evidence. Created in Cycle D (priority 5); no response letter existed before this file. All artifact paths are relative to the repository root. Canonical paper: `paper/acl/main.tex` (current SHA-256 `e7c68b92d7d4f3f8bf3189705cc4cfdb579060f7346eb964ccf7bdcf4ee8354b` after the Cycle F page-limit compression; earlier states: `6405577c…` after Cycle E, `28f0338e…` after Cycle D, `a9232621…` after Cycle C, `d1a6ae5a…` at the E9 audit baseline). Canonical `paper/acl/main.pdf` was rebuilt by byte-promotion of the Cycle F verified compile (`docs/review_text_f/promotion_record.json`; pre-promotion files preserved in `docs/review_text_f/pre_promotion_snapshots/`). The reviewer's original message is recorded verbatim in `docs/review_text_d/comment4_user_text.md`.

Program discipline: each item ran (or will run) through the user-approved cycle template 0–7: 0 read/plan, 1 work, 2 smoke/compile, 3 independent review, 4 verified full run/apply, 5 result analysis, 6 topic-deviation review, 7 next plan. No model loading, no decoding reruns, no figure edits, frozen thresholds 0.85/0.90 and frozen NI margins [-1, -0.5, -0.25, -0.1, 0] pp throughout; no commits were made (working-tree state only).

## Comment 1 — official test and generalization evaluation

> "First concern is that most experiments are on 256 training samples. Reviewers must raise concern about this. I'd strongly recommend evaluating on the official test and generalization sets if possible."

- **Cycle**: A (complete; all gates A0–A7 passed).
- **Changes**: GRU (three seeds) evaluated on the official COGS test (3,000) and generalization (21,000) splits with existing frozen weights, via the E8 experiment; results reported in the paper's Table `tab:testgen` (Section `sec:res-halt`) with per-split call ratios and non-inferiority verdicts against forced e3 at the frozen -0.5pp margin. The test/gen splits were unsealed for this official evaluation only after every threshold was frozen, and the paper states this and that no setting was selected on them (`sec:data`, line 466).
- **Evidence**: `runs/gate_exp/supp/e8_test_gen_baselines.json` (summary; policies forced_e0/e1/e3, halting, gate0_only, entropy_matched, margin_matched, random_matched_0/1/2 per seed and split); per-sample files `runs/gate_exp/supp/e8_test_gen_baselines_per_sample_{test,gen}_s{0,1,2}.jsonl`; audit `runs/gate_exp/supp/review_e8_audit.json` (passed=true, 900 checks, 0 failures); combined table `results/review_e8_combined.csv` / `.md` (60 rows); audit script `scripts/audit_e8_review.py` with tests `tests/test_audit_e8_review.py`.

## Comment 2 — direct e1 comparison and simple halting baselines

> "As e1 already performs quite well in Table 2, I'd like to see a direct comparison against it, along with some other simple halting baselines."

- **Cycle**: A (complete; merged with comment 1 into one table, per the user-approved plan).
- **Changes**: Table `tab:testgen` and its discussion report halting vs forced-e1 directly on test and generalization (halting matches e1's exact match within +0.33/-0.03/-0.07pp at about half its calls on test; e1 loses 0.8–5.0pp vs e3 on generalization while halting keeps e3's accuracy with 60–64% of e1's calls). Simple halting baselines included: forced-e1 and forced-e3; call-matched random halting (three runs per seed-split, matched to the frozen rule's stop rates — falls to forced-e0 accuracy); the single-gate (first-gate-only) baseline; and alternative confidence signals (entropy-gated and margin-gated), all on both official splits.
- **Evidence**: same E8 files as comment 1; baseline policies enumerated in `runs/gate_exp/supp/e8_test_gen_baselines.json`; single-gate call-cost clause verified in Cycle D (`paper/acl/review_text_d/compile_report.json`, first-gate extra calls 3.45–6.78% over six seed-split pairs, exact per-sample totals recorded).

## Comment 3 — novelty vs Geiping et al. (2025)

> "Make the novelty clearer compared to existing adaptive inference methods, particularly Geiping et al. (2025)."

- **Cycle**: C (complete; all gates C0–C7 passed).
- **Changes**: read the original paper (arXiv 2502.05171v2, 37 pp.) before editing; the related-work sentence (line 52) now states precisely what they do — train a shared block for randomly sampled recursion depths, unroll it to arbitrary depth at test time, and demonstrate zero-shot per-token exits when the KL divergence between successive iterations falls below 5×10⁻⁴ — against what we do: measure per-refinement fixes/breaks on a frozen sequence model without changing model or training, and verify that saved computation is actually not executed. Ten further evidence-backed wording/caption corrections were applied in the same cycle (approved lines 35, 71, 466, 471, 565, 574, 590, 694, 696, 705). The citation and BibTeX entry pre-dated the cycle and were not edited; the venue (NeurIPS 2025) was later verified externally (Cycle D, `docs/review_text_d/geiping_venue_check.md`).
- **Evidence**: `docs/review_text_c/geiping_2502.05171v2.pdf` / `.txt` (SHA-256 96f45436… / 78b4b2d0…); reading record `docs/review_text_c/geiping_reading_record.json`; change plan `docs/review_text_c/change_plan.md`; applied compile `paper/acl/review_text_c_applied/compile_report.json` (12 pages, 0 errors); C5/C6 review verdicts PASS with 0 critical/0 major.

## Comment 4 — evolutionary search as secondary finding (Cycle E, COMPLETE)

> "The evolutionary search gains seem quite small. I'd keep this as a secondary finding and focus more on early halting and latent dynamics."

- **Cycle**: E (complete; E3 fact review PASS 0/0/3, E3 technical review PASS 0/0/4, E4 applied, E5 result-analysis PASS E6 0/0/2, E6 topic-deviation PASS E7 0/0/0; records in `docs/review_text_e/result_analysis.md` and `docs/review_text_e/topic_review.md`).
- **Changes** (title kept unchanged per explicit user decision on the retitle question):
  - Framing edits recasting the search as an explicitly secondary probe everywhere it is introduced: intro motivation (line 43, "As a secondary probe,"), framework components (line 45, "A secondary component searches..."), experiment questions (line 461, two primary questions + secondary probe), design (line 494, "the last a secondary study"), results roadmap (line 499, "closes with the secondary search"), conclusion (line 707, "as a secondary probe"). All numbers and citations in these sentences are byte-preserved.
  - Relocated the dev-set halting confirmation paragraph from the end of the search section into the halting results section (after the test/gen discussion, "Finally," -> "Separately,"), so the halting section now carries all three frozen-rule confirmations (dev, test, gen) and the search section ends on its own transfer result.
  - No condensing, no reordering beyond the relocation, no result deletion, no figure changes.
- **Evidence**: candidate compile `paper/acl/review_text_e/compile_report.json` (12 pages, 0 errors, 0 LaTeX warnings; page count identical to the pre-edit compile); cycle records `docs/review_text_e/result_analysis.md` and `docs/review_text_e/topic_review.md`; stored data for the unchanged gain claims: `runs/gate_exp/stage2/optimizer_summary.json` (median gain 0.52pp = one of 192 inner examples), `runs/gate_exp/stage2/alpha_confirm.json` (one of three selected policies passes outer confirmation at -0.5pp), transfer 4/9 non-inferior.
- **Note**: the reviewer's closing remark "I agree with simplifying Figure 1 as well" remains out of scope: the user's standing instruction is that fig:framework and all figures remain untouched.

## Comment 5 — zero-width intervals and the non-inferiority margin

> "Please double-check the zero-width confidence intervals in Table 3 and justify the non-inferiority margin."

- **Cycle**: B (complete; all gates B0–B7 passed).
- **Changes**: (a) zero-width intervals explained in the paper (line 565): they arise when halting and forced-e3 have the same exact-match outcome on every stored example — absence of discordant pairs, not measured precision (with none in 256 examples, the 95% upper bound on the discordant rate is 1.16%); (b) exact per-sample McNemar-style tests computed from stored data without rerunning models; (c) the -0.5pp margin justified as a pre-fixed reporting convention, compared against seed spread (4.7pp across GRU seeds on the 256 subset; 11.3/22.3/31.6pp for Vanilla RNN/Transformer/LSTM) and against the 0.39pp granularity of one example, with every verdict recomputed at margins -1/-0.25/-0.1/0 pp as a sensitivity analysis (line 471); (d) margin-0 verdicts reported per row in `tab:testgen`'s caption and prose (test: non-inferior on all three seeds; gen: s2 non-inferior, s0 worse, s1 inconclusive).
- **Evidence**: `scripts/review_e9_audit.py` with tests `tests/test_review_e9_audit.py`; audit `runs/gate_exp/supp/review_e9_audit.json` (passed=true, 818 checks, 0 failures, 51 rows); `results/review_e9_combined.csv` (51 rows, 69 columns) / `.md`; input manifest `docs/review_e9_input_manifest_v2.json` (125 files; extended without supersession loss by `docs/review_e9_input_manifest_v3.json` in Cycle D); resource gate `scripts/review_e9_resource_gate.py` + `runs/gate_exp/supp/review_e9_resource_gate_v3.json`.

## Cycle D additions (not tied to a single comment)

- Fixed the residual factual imprecision flagged by the C3 fact review: first-gate extra-call range corrected from "4--7%" to the evidence-backed "3.45--6.78%" (line 590); candidate compile and reviews: `paper/acl/review_text_d/` (12 pages, 0 errors; D3 fact review 0 critical/0 major/0 minor, D3 technical review 0 critical/0 major/3 minors, both PASS).
- Verified the Geiping BibTeX venue externally; no bib edit needed (`docs/review_text_d/geiping_venue_check.md`).
- Recorded the canonical-PDF staleness per the user's decision to keep `paper/acl/main.pdf` as is at that time (`docs/review_text_d/staleness_record.md`); superseded at Cycle F closure by the user-approved byte-promotion (`docs/review_text_f/promotion_record.json`).
- Received and recorded the reviewer's original message (`docs/review_text_d/comment4_user_text.md`).

## Cycle F additions (SRW page-limit compression; user-requested at closure)

- Compressed the content to fit the SRW long-paper limit (8 content pages + unlimited references; Limitations does not count): the Conclusion now ends on page 8 and Limitations/References start on page 9 (compile is 11 pages total, down from 12).
- Method per user decision "排版优先+兜底": layout-only first (zero paragraph changes) — `\arraystretch` 0.88 in 7 tables, `\scriptsize` in 8 tables (extending tab:testgen's existing precedent), caption skips 1.5pt/1pt in all 9 tables; the authorized fallback removed exactly one redundant caption sentence from tab:testgen ("Only the GRU was evaluated on these splits, with thresholds chosen on a GRU training fold."), whose information is duplicated nearly verbatim in the Limitations section and paraphrased in sec:data. No result, number, citation, table row, figure, or paragraph changed.
- Evidence: plan `docs/review_text_f_plan.md`; candidate compile + report `paper/acl/review_text_f/` (11 pages, 0 errors, 0 LaTeX warnings); F3 fact review PASS (0/0/1) and technical review PASS (0/0/3); applied to canonical with pre-apply snapshot `docs/review_text_f/main_pre_apply_snapshot.tex`; canonical PDF byte-promoted with `docs/review_text_f/promotion_record.json` and pre-promotion snapshots.
