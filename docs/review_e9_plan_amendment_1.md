# Review E9 B0 amendment 1 — inventory reconciliation

## Governing inputs and decision

- `docs/review_e9_plan.md` remains the base plan. This amendment supplements it before B1; it does not authorize paper edits, new decoding, or a broader opt5 experiment.
- Governing input manifest is now **`docs/review_e9_input_manifest_v2.json`** (125 files), SHA-256 `4abff364e3692ac2312e8932241e849e7c542dde23d17e156610ee06c558ba58`. It preserves all 117 v1 records and adds eight provenance files. V1 is retained unchanged.
- Added inputs: `stage2_core.py`, `p3r_core.py`, raw COGS train/dev, the two historical data-usage documents, and `feat_stats_s1/s2.json` (s0 was already in v1).
- **B0 decision: proceed to B1 only with the restrictions below.** The outer interval remains endpoint-only; missing outcomes must not be reconstructed from another policy.

## 1. Outer/transfer policy identity is not one continuous chain

Independent recomputation from the frozen 45 search JSON files establishes:

| Model seed | Best inner EM | Number of tied search files | Tied algorithms / optimizer seeds |
|---|---:|---:|---|
| s0 | 0.8697916666666666 | **7** | DE o0/o1/o2; GA o0/o2; MGA o0/o1 |
| s1 | 0.8489583333333334 | **1** | GA o1 only |
| s2 | 0.8958333333333334 | **2** | DE o0; GA o2 |

`stage2_alpha_confirm.py` iterates an unsorted `glob.glob()` and replaces the incumbent only on strict `>`. `alpha_confirm.json` stores `best_algo` and `best_inner_em`, but not the source search path, optimizer seed, selected genotype, or feature-stats hash. Therefore:

- Stored outer labels are s0 DE, s1 GA, s2 DE. The exact selected s0/s2 vector is **not identifiable from the stored output**. Even s1's unique current argmax is a provenance inference from current files, not a source binding stored by the run.
- `p3r_core.load_frozen_stats(seed)` shows the current script reads `feat_stats_s{seed}.json`; the outer JSON does not hash those inputs. B1 may verify current-file consistency, but must label run-time binding as incomplete rather than proven.
- All 12 Stage2 eval files, including the nine non-GRU transfer targets, store the same transfer genotype as `stage2_gru_s0_GA_oseed0.json`: `[4.6015415179137396, 0.08221706069339474, -1.0178267018571454, 0.6868882277652697, 1.1389046174846913]`. None of the three current s0 DE candidates equals that vector.
- B1 must recompute tie counts and genotype equality, and output `outer_policy_identity=label_only_unresolved_tie` for s0/s2. It must not select a tied vector retroactively or claim that the outer endpoints belong to transfer GA.

### Required later text handoff (not edited in cycle B)

- `main.tex:71`: “for each model seed … confirmed … then applied unchanged” to all target architectures does not match the stored per-seed outer DE/GA/DE labels versus the single GRU-s0 GA transfer chain.
- `main.tex:694`: the s0 tie statement omits MGA and miscounts the ties; “GA is the policy carried forward” conflicts with the outer script's selected `best_w` and stored s0 DE label. Only one selected policy per seed was outer-evaluated, so “DE is the best outer-fold algorithm” is not an outer algorithm comparison.
- `main.tex:705`: outer passage is s2 DE whereas transfer is GRU-s0 GA; “the same frozen policy” must not link those two results. The nine targets do share one GA with each other.
- These are text lines outside the framework figure. **`fig:framework` and all figures remain untouched.** B5 carries the evidence into the later reviewed text cycle; B6 rejects any attempt to silence these findings by expanding scope or editing the figure.

## 2. Development-set provenance is limited

- E4's docstring says “fresh, never-touched” and claims manifest verification, but `docs/p0_data_usage_ledger.md` and `docs/p0_current_experiment_audit.md` record dev as already consumed / not available as a fresh confirmation. Existing E4 JSON does not contain a complete run history proving the current paper's “evaluated once” wording.
- The code hashes `data/raw/COGS/dev.tsv` but reads rows through `H.load_dev_rows()` from `data/cogs/dev.tsv`; it does not actually open `configs/cogs_manifest.json` for the asserted check.
- Independent B0 hashing found raw and working train/dev files byte-different because of CRLF/LF representation, but normalized text identical. Their normalized hashes match `configs/cogs_manifest.json` (train `220b3804…`, dev `ab66388a…`). This is not evidence of a content mismatch.
- B1 shall verify and report the two-path/normalized-hash fact and mark `dev_usage_history=incomplete`. It shall not fail the numerical audit merely because historical usage is incompletely recorded. B5 shall hand off the prohibition on calling dev fresh, untouched, or proven one-shot.

## 3. Critical factual handoff outside the E9 numerical scope

The inventory found, and the main agent independently recomputed from the already-frozen 45 search JSON files, a separate paper-fact issue:

- `main.tex:35` says the derivative-free search moves EM “by at most one example” of the 192-example subset.
- `stage2_gru_s1_GA_oseed1.json` has baseline EM 0.828125, best EM 0.8489583333333334, and `em_vs_alpha1=0.02083333333333337`: **+2.08333pp = 4/192 examples**. Eleven search runs exceed one example. This rejects the unqualified abstract wording; it does not by itself recompute or reject any median claim.

This is a **critical later text-scope handoff**, not permission to add opt5 fitness replay to B1, edit the paper now, or guess the missing comment-4 text. C0/C6 must decide its ownership explicitly. The inner-search 192-row fitness records are not being reconstructed without decoding.

The inventory also reported a possible optimizer Conv mean/exclusion-rule discrepancy. That lead has **not** been independently verified in B0 and is not an established finding or B1 requirement; it remains an untriaged lead for later scope review.

## 4. Unchanged restrictions

- No model loading, decoding, full E8/E9 rerun, test/gen tuning, new margin selection, or overwriting existing outputs.
- No paper/BibTeX/figure edits in B. Comment 4 remains blocked pending its original text.
- E9 transfer code is example bootstrap (`groups=None`); original Stage2 used 256 unique manifest keys with a different RNG/order-statistic method. Keep the methods distinct.
- Outer alpha confirmation remains endpoints/verdicts/provenance only. P2R1/P3R3/256-row/other-640-row aggregates are not substitutes for its missing paired per-example policy outcomes.
