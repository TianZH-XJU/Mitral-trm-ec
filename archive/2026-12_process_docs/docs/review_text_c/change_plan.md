# Cycle C change plan — reviewed paper-text corrections

Status: C1 plan only. No canonical paper or BibTeX file has been edited. All replacements below are proposals for the isolated C2 candidate. `fig:framework` and all figures remain untouched.

Baselines:

- `paper/acl/main.tex` SHA-256 `d1a6ae5a8546dcda6a4d44c7fb3dcfd5c632fa2c3f4b7ba7a92ca258b6c0d83f`
- `paper/acl/references.bib` SHA-256 `aa8b6c528cf2c268d1c49c0e66ecaa09d2210e70acc3918500ac73865fdfc8a7`
- Geiping reading record: `docs/review_text_c/geiping_reading_record.json`, SHA-256 `7cb9d2c8498531d02b8928eaa30e9d928e23453cb860ff0ebbcde1949200ed8b`
- Full E9 audit: `runs/gate_exp/supp/review_e9_audit.json`, SHA-256 `f66ce582a9ed3b348d8e0fcafe08bf375a87efecc97d19d644666fc042a6b1a2`
- B5/B6 conclusions are recorded in the session handoff and reflected by the artifacts above.

## 1. Comment 3 / Geiping distinction — `main.tex:52`

Current:

```latex
Closest to our setting, recurrent-depth language models \citep{geiping2025recurrent} iterate a block that was pretrained for this recursion to an arbitrary depth, and they demonstrate zero-shot per-token exits triggered by the change between adjacent iterations.
```

Proposed:

```latex
Closest to our setting, recurrent-depth language models \citep{geiping2025recurrent} train a shared block for randomly sampled recursion depths, unroll it to arbitrary depth at test time, and demonstrate zero-shot per-token exits when the KL divergence between successive iterations falls below $5\times10^{-4}$.
```

Evidence: Geiping reading record, pages 1, 4, and 10. The original supports arbitrary test-time depth, variable-depth training, zero-shot per-token exits, and the KL/successive-step threshold. The replacement also makes clear that this is a different training/testing regime from TRACER's frozen sequence model.

## 2. Abstract search claim — `main.tex:35`

Current:

```latex
A derivative-free search over latent step sizes, which we report as a secondary negative result, moves exact match by at most one example of a 192-example subset and passes held-out confirmation on one of three seeds.
```

Proposed:

```latex
A derivative-free search over latent step sizes, which we report as a secondary negative result, improves the 192-example inner-subset exact match by as much as four examples in a single search run and passes held-out confirmation on one of three seeds.
```

Evidence: B4/B5 reverified `stage2_gru_s1_GA_oseed1.json`: `em_vs_alpha1=0.02083333333333337`, i.e. +2.0833 pp = 4/192 examples; 11 runs exceed one example. This replacement does not alter the existing median claim in the conclusion, which B0 did not reject.

## 3. Step-size policy chain — `main.tex:71`

Current final sentence:

```latex
For each model seed, the best inner-fold policy is frozen with its feature-normalization statistics, confirmed once on a 640-sample outer fold, then applied unchanged to Vanilla RNN, LSTM, and Transformer.
```

Proposed:

```latex
For each model seed, the search freezes one selected inner-fold policy with its feature-normalization statistics and evaluates it on a 640-sample outer fold; separately, the GA policy frozen from GRU seed 0 is applied unchanged to Vanilla RNN, LSTM, and Transformer.
```

Evidence: `alpha_confirm.json` stores outer labels s0 DE, s1 GA, s2 DE but not selected genotypes. All 12 transfer evaluation files share the genotype stored in `stage2_gru_s0_GA_oseed0.json`. This wording separates outer confirmation from the transfer chain.

## 4. Outer-fold tie and algorithm claim — `main.tex:694`

Current:

```latex
Policies are selected on the inner fold before the outer fold is read, so Table~\ref{tab:alpha_confirm} reports outer-fold outcomes for diagnosis, not for selection: for $s_0$, GA and DE reach the same inner-subset best and GA is the policy carried forward, even though DE is the best outer-fold algorithm listed for $s_0$.
```

Proposed:

```latex
Policies are selected on the inner fold before the outer fold is read, so Table~\ref{tab:alpha_confirm} reports one selected policy per seed for diagnosis, not for selection. The stored outer labels are DE for $s_0$, GA for $s_1$, and DE for $s_2$; seven current $s_0$ search files and two current $s_2$ files tie the stored inner-best EM, and the selected genotypes were not stored. The table therefore reports selected-policy outcomes, not an algorithm comparison.
```

Evidence: B0/B4 tie audit. s0 has seven tied files (DE, GA, and MGA variants); s2 has two. Only one selected policy per seed was outer-evaluated, and `alpha_confirm.json` does not store the selected genotype or source search path.

## 5. Conclusion policy chain — `main.tex:705`

Current:

```latex
As a secondary result, evolutionary search changes little: the median gain is one sample of the 192-example inner subset, no optimizer wins consistently, the selected policy passes outer confirmation on one of three seeds, and the same frozen policy is non-inferior on four of nine transfers.
```

Proposed:

```latex
As a secondary result, evolutionary search changes little: the median gain is one sample of the 192-example inner subset, no optimizer wins consistently, one of the three selected policies passes outer confirmation, and the GRU seed-0 GA transfer policy is non-inferior on four of nine transfers.
```

Evidence: outer passage is s2 DE; transfer is the GRU-s0 GA policy. The phrase “same frozen policy” must not link those two chains.

## 6. `tab:testgen` margin-0 caption — `main.tex:574`

Replace this clause:

```latex
Every row is non-inferior to forced $e_3$ at the $-0.5$pp margin and, except generalization $s_0$, also at margin 0;
```

with:

```latex
Every row is non-inferior to forced $e_3$ at the $-0.5$pp margin; at margin 0, all three test rows and generalization $s_2$ are non-inferior, generalization $s_0$ is worse, and generalization $s_1$ is inconclusive;
```

The remainder of the caption stays unchanged.

Evidence: B4 sensitivity grid. At margin 0, test s0/s1/s2 are non-inferior; gen s0 is worse, gen s1 is inconclusive, and gen s2 is non-inferior. Body text at `main.tex:590` is already correct.

## 7. Data-use chronology — `main.tex:466` and `main.tex:696`

Replace:

```latex
the test and generalization splits were opened once, after every threshold was frozen, to evaluate the three GRU seeds (Section~\ref{sec:res-halt}); they were not used to select any setting
```

with:

```latex
the test and generalization splits were opened for the official evaluation after every threshold was frozen (Section~\ref{sec:res-halt}); they were not used to select any setting
```

Replace:

```latex
a further check applies the frozen threshold policy once each to the development, test, and generalization sets.
```

with:

```latex
a further check applies the frozen threshold policy to the development, test, and generalization sets; the development set has prior diagnostic use and is not a fresh holdout.
```

At `main.tex:696`, replace:

```latex
Finally, the frozen threshold rule evaluated once on the 3{,}000-example development set
```

with:

```latex
Finally, the frozen threshold rule evaluated on the 3{,}000-example development set
```

Evidence: `docs/p0_data_usage_ledger.md` and `docs/p0_current_experiment_audit.md` mark dev as already consumed. B4 records `dev_usage_history=incomplete`. Test/gen are already-used evaluation splits, not a fresh holdout.

## 8. Random-baseline matching — `main.tex:494` and `main.tex:590`

No edit proposed. Current wording already says baselines are “matched on training examples only,” and results say random halting is “matched on training examples to the stop rates.” It does not claim exact iso-call matching on test/gen. B4/E8 confirms random policies are stop-rate matched; call ratios differ from halting on official splits.

## 9. Margin-gate evidence — `main.tex:590`

Current:

```latex
A margin gate reproduces the predictions of the top-1 gate, and an entropy gate is 0.2pp lower on test but 0.8pp above forced $e_3$ for one generalization seed.
```

Proposed:

```latex
A margin gate differs from the top-1 gate on at most one stored example per seed-split pair (never on test), so this is agreement of exact-match outcomes rather than token sequences; an entropy gate is 0.2pp lower on test but 0.8pp above forced $e_3$ for one generalization seed.
```

Evidence: E8 per-sample files. Margin-vs-halting exact-match differences are 0/0/0 on test seeds and 1/1/0 on gen seeds. Stored outcomes do not record token sequences, so “reproduces the predictions” overstates the evidence.

## 10. Bootstrap-unit qualifier — `main.tex:471`

Current:

```latex
Non-inferiority (NI) holds when the lower bound of a 95\% group-cluster bootstrap interval on $\Delta$EM reaches $-0.5$pp or above; the point estimate alone never decides it.
```

Proposed:

```latex
Non-inferiority (NI) holds when the lower bound of a 95\% bootstrap interval on $\Delta$EM reaches $-0.5$pp or above; the point estimate alone never decides it. Most intervals resample template groups, while the cross-architecture transfer intervals resample examples.
```

Evidence: B4 method registry. E9 transfer uses example bootstraps (`groups=None`), while halting/dev/test/gen and Stage2 subset intervals use template groups. The outer step-size intervals are endpoint-only stored checks.

## 11. Zero-width wording — `main.tex:565`

Current:

```latex
For six of the nine non-inferior seeds (all GRU and LSTM seeds), halted and forced-$e_3$ decoding agree on every example, which makes the interval $[0.00,0.00]$.
```

Proposed:

```latex
For six of the nine non-inferior seeds (all GRU and LSTM seeds), halted and forced-$e_3$ have the same exact-match outcome on every stored example, which makes the interval $[0.00,0.00]$.
```

Evidence: B4 found eight zero-discordance rows, including the six 256-subset GRU/LSTM e3 rows. Agreement is in binary exact-match outcomes; token sequences were not stored, and the following sentence already explains the 1.16% zero-event bound.

## 12. Reference entry

No BibTeX edit proposed. `geiping2025recurrent` has the correct title, author order, and arXiv eprint. The PDF itself does not state an acceptance venue, but the arXiv fields are self-sufficient and the C plan does not require changing external venue metadata.

## 13. Comment 4

BLOCKED. The original reviewer text for comment 4 has not been supplied. Do not draft, infer, or reserve any content for it in Cycle C.
