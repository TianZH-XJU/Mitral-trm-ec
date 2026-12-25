# TRACER manuscript review and minimal-change audit (2026-12-25)

## Scope and reproducibility boundary

Reviewed the current `main` manuscript, English and Chinese TeX sources, bibliography, the E8/E9 audit protocol and statistical report, the Cycle E/F revision records, and the repository head at commit `474bdfbeb6f4a0d00f9e454d46cf2008f1b64933`.

The screenshot refers to `docs/review_text_h_plan.md` and `scripts/e10_to_tables.py`. Neither path exists on the current `main` branch (GitHub contents lookup returned 404), and no `review_text_h` branch is present. Therefore the exact 12 old→new hunks and the three generated E10 tables cannot be line-by-line approved from the repository. This report does not pretend otherwise. No test/generalization data, model outputs, thresholds, or research claims have been changed.

The official COGS test and generalization splits were already opened on 2026-12-24 (see `docs/REVIEW_RESPONSE_AUDIT_PLAN.md`). They are not untouched holdouts. Frozen thresholds remain 0.85/0.90. No retuning or new evaluation on those splits is part of this review.

## Overall assessment

The current draft has a coherent empirical story and a meaningful strength: it distinguishes predicted exit depth from actually executed calls, and audits skipped computations with forward hooks. It also reports negative and inconclusive outcomes rather than hiding them. The biggest acceptance risks are not English style; they are (i) limited statistical resolution in the 256-example cross-architecture subset, (ii) generality of conclusions from one dataset and one architecture on official splits, (iii) method positioning against Geiping et al. and CALM, and (iv) ensuring that the final E10 tables do not introduce provenance, denominator, or multiple-comparison ambiguity.

The strongest defensible central claim is: a frozen top-1 threshold rule can reduce executed refinement calls substantially on the studied COGS recursive parsers; it is non-inferior on most but not all cross-architecture seeds, and is non-inferior to forced depth-3 on the three GRU seeds for each official split. It is not yet a general claim that token-level confidence halting is safe for recursive sequence models broadly.

## What is already strong and should be preserved

1. **Executed-compute evidence.** The active-subset executor and hook audit directly address the gap between a predicted exit and computations actually skipped. Preserve this as the paper's primary technical contribution.
2. **Failure reporting.** Table `tab:halt12` reports two clearly worse seeds and one inconclusive seed. Keep them prominent; do not aggregate them away.
3. **Official split scope.** Table `tab:testgen` is GRU-only and correctly separates test/generalization. Keep that scope explicit in abstract, captions, and conclusion.
4. **Latent trajectory restraint.** Current text treats cross-architecture state summaries as descriptive, not controlled cell ablations, and warns against comparing absolute norms. Keep this caveat.
5. **Step-size search as secondary.** The current evidence supports a small, resolution-limited inner-fold gain and weak outer confirmation. Keep it secondary; do not turn it into the headline.

## Findings and recommended actions

### Must fix before submission

**A. Make every table verdict self-interpreting.**
- The current `tab:trans` table has four checkmarks and five blank NI cells, although the prose says four non-inferior, five inconclusive, none worse. Blank is ambiguous (inconclusive, untested, or accidentally omitted).
- This review branch changes only this presentation issue: the five blanks are marked `?`, and the caption defines `? = inconclusive`. No numeric cell or verdict changed.
- The same principle should be applied to all E10 tables: every NI/status column needs explicit symbols for non-inferior, worse, and inconclusive; never use an empty cell to encode a statistical state.

**B. Preserve the zero-discordance caveat.**
- In the 256-example subset, some comparisons have zero discordant pairs, so the paired bootstrap interval is exactly `[0,0]`. The E9 sensitivity report gives a 95% upper bound of 1.163% on the underlying discordance rate when no discordance is observed in 256 examples.
- This is not a precise estimate of zero risk and does not establish a practical 0.5pp non-inferiority margin by itself. Keep the existing explanation near the result table and avoid using `[0,0]` as standalone evidence of strong equivalence.
- Distinguish the inferential target: the 1.163% bound concerns the rate of discordant examples, not a one-sided confidence bound on `Delta EM`. Do not conflate the two.

**C. Keep the official-split claim scoped to GRU.**
- The official COGS test/generalization comparisons concern GRU seeds only. The six GRU seed×split rows pass the paper's -0.5pp NI rule; at a zero margin, generalization seed 0 is worse and seed 1 inconclusive.
- Cross-architecture Table `tab:halt12` is the 256-example training subset, not official test/generalization evidence. Avoid phrases such as “all architectures pass on official data.”

**D. Fix test/gen provenance language.**
- State consistently that test and generalization were opened after thresholds were frozen on 2026-12-24 and are already-used official evaluation splits, not untouched holdouts.
- Do not use words such as “fresh”, “untouched”, or “first confirmation” for those splits. Do not select or revise thresholds, margins, baselines, or headline claims based on them.

**E. Verify E10 generated tables from machine-readable sources before inserting them.**
- The E10 generator and three table outputs are absent from this repository state. When supplied, verify every displayed cell against the raw JSON, including denominator, row count, missingness, bootstrap unit, NI margin, and sign convention.
- For each table record the script version, input JSON paths/hashes, and exact generation command. The source of a caption should say whether estimates are per-example, per-template/group, per-seed, or pooled.
- For the Table B 18×5 grid, explicitly label what the five columns represent and distinguish model/seed rows from optimizer repeats; avoid treating correlated runs as independent samples.

### Strongly recommended, minimal prose changes

**F. Abstract and introduction.**
- Keep the headline about audited executed-call savings, but pair the cross-architecture result with its exceptions in the same compact unit: nine non-inferior, two worse, one inconclusive among twelve subset architecture-seeds.
- State the official-split evidence as GRU-only. Do not imply that the 26–32% call ratio is achieved for all architectures on the official test and generalization sets.
- The step-size result should remain labelled secondary and resolution-limited.

**G. Related work: Geiping et al. and CALM.**
- Explain the distinction by what is controlled and what is measured: recurrent-depth language models train their shared block with random recursion-depth exposure and use an iteration-change/KL criterion for zero-shot exits; TRACER studies frozen, small supervised recursive parsers, uses pre-refinement top-1 confidence gates, and validates actual skipped calls with hooks.
- Compare to CALM as an adaptive language-model inference method, not as though it used the same training protocol or evaluation target. State the difference in one short, contrastive sentence.
- Any KL-exit compute ratio (the screenshot mentions 63–77%) must be defined with its exact denominator, dataset/split, checkpoint, and batching/execution protocol. Do not compare it directly with TRACER's 26–32% call ratio unless the numerator/denominator and counted operations are genuinely aligned. If the protocols differ, state that it is a separate reference baseline, not a head-to-head efficiency comparison.

**H. Conclusion and Limitations.**
- Keep the two central contributions (halting plus trajectory audit) ahead of the step-size search.
- Retain the single-dataset, compact-model, three-seed, CPU, and GRU-only official-split limitations.
- Add a short note that the -0.5pp NI margin is a reporting convention rather than an application-derived tolerance, and that multiple row-wise tests are not multiplicity-corrected, unless the target venue's format requires this to be in the protocol section only.

## Screenshot H1–H12 crosswalk

The exact old→new strings are unavailable with the H plan file, so these judgments are by topic and existing source evidence, not a claim that each hunk has been applied.

| Hunk | Audit judgment | Minimal-change direction |
|---|---|---|
| H1 official test scope | Already partly present | Keep GRU-only wording; preserve all six split rows and their margin-0 caveat. |
| H2 zero-width CI + one-sided statement | High priority | Keep `[0,0]` explanation and 1.163% discordance upper bound; label its estimand correctly. |
| H3 baseline paragraph + precise e0 + KL exit | Conditional | Compress only duplicated prose; verify any e0 number and KL baseline from raw results. Distinguish Geiping criterion. |
| H4 dev forced-e3 baseline | Needs source-level verification | Current English text says “frozen base depth”; change to forced-`e_3` only if E4 JSON proves that is the comparator for all rows. |
| H5 Table 4 caption bootstrap unit | Recommended | Specify group/template-cluster bootstrap for the stated CI; do not imply McNemar p-values are clustered. |
| H6 six→four | Unclear without H plan | Do not apply a count replacement until the affected sentence/table and denominator are identified. |
| H7 Table 9 caption + five `?` | Safe and applied on this branch | Five blank NI cells are now `?`; caption defines inconclusive. |
| H8/H9 Geiping/CALM distinction + KL compute | Recommended but evidence-gated | Clarify methods; add percentage only with reproducible KL run and aligned denominator. |
| H10 abstract | Recommended | Bring failure/inconclusive counts nearer to 9/12; scope official result to GRU. |
| H11 conclusion | Recommended | Preserve failure cases and state the scope without claiming generality. |
| H12 limitations | Recommended | Keep compact but explicit on dataset, sample size, seeds, architecture and inferential scope. |

## Other issues to resolve before final freeze

1. **Audit-script alignment.** Some historical consistency scripts target legacy table labels. Do not interpret a failure from a stale script as an experiment failure; create/update a manuscript audit that parses the current labels and tables.
2. **Chinese source synchronization.** `paper/acl/zh/zh_main.tex` is generated from the English source by `scripts/_build_zh.py`. Regenerate it after final English edits, then verify table symbols, captions, numbers and references; do not manually leave the two manuscripts out of sync.
3. **Page limit.** The current committed `main_pdf.txt` has 10 pages total, with the references extending to the last page. For SRW 2025 format, the recorded Cycle F plan says 8 content pages plus unlimited references/appendices and that Limitations is outside the content count. Do not infer acceptability from total PDF pages; verify the exact final content boundary after adding the E10 tables and cite the venue-specific rule used.
4. **Build validation.** Recompile English (pdflatex/BibTeX sequence) and Chinese (XeLaTeX/BibTeX sequence) in isolated candidate directories. Check undefined citations/refs, overfull boxes, float placement, and PDF page boundary. The last compile record in this repository is for an earlier candidate, not the current H changes.

## Change made in this review branch

- Branch: `review/minimal-table-ni-clarity-2026-12-25`
- File: `paper/acl/main.tex`
- Change: five blank NI cells in `tab:trans` changed to `?`; caption now defines `?` as inconclusive.
- No numeric results, experiment settings, thresholds, baseline definitions, references, or main-branch files were changed.
- Current English TeX on this branch has blob SHA `1f6d2b7bf6f6cfe724a4bed2eef49821c35619de`.
- Chinese TeX was not regenerated; regenerate it after the full text/table cycle rather than make this isolated English table edit permanently bilingual-inconsistent.
- This is a review branch, not yet a submission-ready compiled candidate; no final PDF was generated or approved.

## Bottom line

Keep the existing research story and its scope. The best acceptance-probability improvement is not another broad rewrite: it is a tightly evidenced final consistency cycle—explicit table verdicts, unambiguous statistical units, no overclaim from small-sample zero-discordance rows, a precise Geiping/CALM distinction, machine-generated E10 tables audited against raw results, and synchronized English/Chinese builds. Do not merge this review branch until the H plan, E10 artifacts, source hashes and final PDF are present and checked.
