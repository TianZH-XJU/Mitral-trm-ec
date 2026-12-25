# Review E9 audit plan (cycle B, step 0)

## Status and authorized boundary

- **B0 complete enough to enter B1:** the table mapping is unique and the outer-fold replay limitation is explicit. This is a plan approval, not an E9 result PASS.
- Audit existing stored results only. Do not load a model, decode, rerun full E8/E9, tune on test/gen, change the frozen `0.85/0.90` thresholds, or choose a new NI margin.
- Do not edit `paper/acl/main.tex`, `references.bib`, any figure (especially `fig:framework`), or existing E8/E9 outputs in cycle B. Text corrections wait for the later reviewed text cycle. Comment 4 remains blocked pending its original text.
- New outputs use `review_e9_*`; existing files are never overwritten. Any correction gets a new version suffix.
- Frozen input manifest: `docs/review_e9_input_manifest.json` (117 files, raw SHA-256; TSV also has CRLF→LF normalized SHA-256).
  - `paper/acl/main.tex`: `d1a6ae5a8546dcda6a4d44c7fb3dcfd5c632fa2c3f4b7ba7a92ca258b6c0d83f`.
  - `runs/gate_exp/supp/e9_stats_sensitivity.json`: `50053cf00603fd5e9fa6e5774e635fe48bd55c1ccdf50d54a1b52490d4fe527f`.
  - Full audit must verify all input hashes before and after execution. A changed input requires a new audit version.

## 1. Canonical paper mapping (label + current source order)

The current source and current `main.aux` agree on table numbers. The label and source order are authoritative; the aux file is generated evidence, not permission to edit it.

| E9 JSON section | Current paper location | Audit treatment |
|---|---|---|
| `table3_256_subset` | **Table 3**, `tab:halt12` | `halting_vs_forced_e3` is in the paper table; `halting_vs_forced_e1` is supplementary and is not represented as a printed Table 3 column. |
| `table7_step_size_outer_fold` | **Table 8**, `tab:alpha_confirm` | Outer-fold step-size confirmation. E9's section name/docstring table number is stale. |
| `table8_step_size_transfer` | **Table 9**, `tab:trans` | Frozen GRU-s0 GA transfer to nine target seeds. E9's section name/docstring table number is stale. |
| `table9_dev_set` | Development-set **prose only**, after Table 9 | There is no current dev table label; do not call this Table 9. |
| `test_split`, `gen_split` | **Table 4**, `tab:testgen` | Official-split GRU comparisons; full margin grid remains supplementary. |
| no corresponding E9 comparison section | **Table 7**, `tab:opt5` | The 45-search summary. Its 45 search JSON files are policy-provenance inputs, not another E9 NI table. |

Thus the E9 docstring's “Table 7 outer / Table 8 transfer / Table 9 dev” mapping must not be copied into new claims.

## 2. Claim → source → method → replay matrix

| Comparison family | n / resampling units | E9 current algorithm | Original stored-summary algorithm | Independent audit scope |
|---|---|---|---|---|
| 256 subset, halting vs e3/e1 | 256 rows; manifest has 256 unique template keys | `np.random.default_rng(0)`, 20,000 resamples, groups from manifest, chunk 2,000, `np.percentile([2.5,97.5])` | Original Stage2 e3 intervals use `np.random.RandomState(0)`, 20,000 group draws and sorted order statistics at indices 500 and 19,500; no original e1 interval is stored | Replay both E9 comparisons for all 12 architecture-seeds; separately replay the 12 original e3 summaries. Validate positional alignment to the 256-row manifest. |
| Outer-fold step size | 640 rows; reconstructed first-640 fold has 139 template groups | No bootstrap: endpoints copied from `alpha_confirm.json`; verdicts computed from full-precision endpoints | `stage2_alpha_confirm.py`: Python `random.Random(0)`, 20,000 group draws, sorted indices 500/19,500 | **Endpoints, verdicts, row/group provenance only.** Policy per-example outcomes were not stored, so no independent interval replay, McNemar test, or zero-discordance bound is permitted. |
| Step-size transfer | 256 rows; E9 passes `groups=None`, hence 256 example units | `default_rng(seed=s)`, 20,000 example bootstraps, percentile intervals | Original Stage2 transfer used the 256 unique manifest keys with `RandomState(0)` and sorted order statistics | Replay all nine E9 intervals and all nine original stored summaries separately. Do not describe E9 Table 8 code as template-group bootstrap. Because the original keys are unique, its effective resampling unit is also one example, but its RNG/stream is different. |
| Development set | 3,000 rows; 1,733 template groups | `default_rng(seed=s)`, 20,000 group bootstraps, percentile intervals; EM and call ratio | Original E4 uses Python `random.Random(0)`, 20,000 group draws and sorted order statistics; EM and call ratio | Replay all three E9 and all three original E4 summaries from the stored JSONL. |
| Official test | 3,000 rows; 1,737 template groups | `default_rng(seed=s)`, 20,000 group bootstraps; halting vs e3 and e1, EM and call ratio | Original E8 uses `default_rng(0)`, **5,000** group bootstraps and percentile intervals | Replay all six E9 comparisons at 20,000 and all six original E8 primary comparisons at 5,000; never expect their endpoints to be bit-identical. |
| Official generalization | 21,000 rows; 8,431 template groups | Same as test, with `seed=s` and 20,000 resamples | Same as test, with seed 0 and 5,000 resamples | Replay all six E9 and all six original E8 comparisons independently; preserve method labels. |

There are **51 E9 comparison rows**: 48 with stored per-example outcomes and three outer-fold endpoint-only rows. Call-ratio intervals exist for 15 E9 comparisons (3 dev + 6 test + 6 gen). Original-summary replay additionally covers 24 Stage2/E4 EM comparisons and 12 original E8 EM comparisons, plus their available call-ratio intervals. Cycle A's independent E8 report is cross-checked, not treated as a substitute for method labels.

## 3. Statistical definitions and acceptance rules

1. **Schema before numbers.** Validate exact row counts, unique and ordered IDs where IDs exist, positional manifest alignment where arrays have no IDs, binary integer EM (`0/1`, not arbitrary truthy values), positive integer calls, nonempty group keys, equal policy/reference lengths, and expected policy/section sets. Missing or malformed fields are critical, not warnings.
2. **Pair direction.** For policy `a` and reference `b`:
   - `loss = #(b=1, a=0)` (reference right, policy wrong);
   - `gain = #(a=1, b=0)` (policy right, reference wrong);
   - `Δpp = 100 * (gain-loss)/n`.
3. **Exact McNemar.** With `d=loss+gain` and `k=min(loss,gain)`, independently compute the two-sided exact binomial value `min(1, 2 * sum_{i=0..k} C(d,i) / 2**d)`; `d=0` gives `p=1`. Use exact integer combinatorics for the stored-data sizes. Probability comparisons use relative tolerance with `abs_tol=0`; zero must equal zero exactly so a tiny nonzero p-value cannot pass as zero.
4. **Zero discordance.** Independently verify `100 * (1 - 0.05**(1/n))`. This is a **one-sided, example-level, non-cluster-adjusted** 95% upper bound. Anchors: n=256 → 1.1633876%; n=3,000 → 0.0998079%; n=21,000 → 0.0142644%. It does not prove zero true discordance, token-sequence equality, or cluster-adjusted precision. Do not apply a bound to the outer fold without its per-example outcomes.
5. **E9 bootstrap.** Reproduce group sums/sizes, `default_rng(seed)`, chunked integer draws, mean or sum-ratio statistic, and NumPy percentile convention without calling `e9_stats_sensitivity.compare/main` or `tracer.bootstrap`. Chunk-size invariance and unequal-group fixtures are required.
6. **Original bootstrap methods.** Implement separate independent engines for Stage2 `RandomState` + sorted order statistics and E4/outer Python `random.Random` + sorted order statistics. Validate each against a naive small-fixture implementation. Do not call the original numerical functions and do not substitute NumPy percentile endpoints for sorted order statistics.
7. **Verdicts.** Use unrounded intervals and apply in order: `lo >= margin` → `non-inferior`; else `hi < 0` → `worse`; else `inconclusive`. Check every margin in `[-1, -0.5, -0.25, -0.1, 0]` pp and recompute all summary counts. In particular, `hi=0` is not `worse`.
8. **Cross-method differences.** Different RNGs, resample counts, and quantile rules may legitimately move endpoints. Record them as method differences, not as errors to be “fixed.” A verdict change is a scientific/text finding for B5 and the later text cycle, never a reason to tune a margin or overwrite results.

## 4. Outer-fold and policy-identity findings frozen in B0

- `alpha_confirm.json` stores full-precision endpoints:
  - s0: Δ=0, CI `[-0.00519031141868509, +0.005272407732864637]` = `[-0.519031, +0.527241]` pp; misses −0.5pp by 0.019031pp.
  - s1: Δ=−0.46875pp, CI `[-1.356589, 0]`pp; `hi=0` means inconclusive, not worse.
  - s2: Δ=0, CI `[-0.469484, +0.537634]`pp; only s2 meets −0.5pp. No seed meets −0.25pp or tighter.
- Read-only fold reconstruction gives 645 outer rows/140 groups; truncating to the actual first 640 gives **139 groups**. Existing P3R3 row IDs/group order match that fold, but its outcomes are not used as a substitute policy.
- P2R1/P3R3 outer files have 645 rows and different policy parameterizations/protocols. They are not the same five-parameter policy on the same 640 rows. For example, P3R3 s0's first 640 J4-vs-J0 rows have zero discordance, incompatible with `alpha_confirm` s0's nonzero interval; P3R3/P2R1 seed-2 baselines also use a different frozen depth. These files are exclusion evidence only.
- The 45 search files and `alpha_confirm.log` identify outer best algorithms as s0 DE, s1 GA, s2 DE. All nine transfer files store the same genotype as `stage2_gru_s0_GA_oseed0.json`: `[4.6015415179137396, 0.08221706069339474, -1.0178267018571454, 0.6868882277652697, 1.1389046174846913]`. Thus outer s0 DE and transfer GA must not be conflated. The exact outer DE genotype/tie-breaking identity is not stored in `alpha_confirm.json`; do not invent it.

## 5. Cycle B execution gates

### B1 — independent audit code

Create `scripts/review_e9_audit.py` and `tests/test_review_e9_audit.py`. Numerical code must not import/call the original E9 `compare/main`, `tracer.bootstrap`, Stage2/E4 bootstrap functions, a model, or a decoder. `tracer.data` may be used only for COGS reading/group keys. Reconstruct the balanced 256 manifest and fold-4 row/group order from raw COGS plus `configs/gate_split.json`; do not import `halting_lib` in the numerical audit.

Required output paths:

- full: `runs/gate_exp/supp/review_e9_audit.json`
- full tables: `results/review_e9_combined.csv` and `.md`
- smoke: new `review_e9_smoke_*` paths

All outputs use exclusive creation/no-overwrite checks. The combined table has 51 E9 rows and retains both E9-section and canonical-paper labels, method/RNG/resample fields, replay status, original-summary fields, all five verdicts, and limitations.

### B2 — bounded smoke

- Synthetic fixtures: asymmetric loss/gain, zero discordance, tiny p, unequal group sizes, singleton groups, margin equality, `hi=0`, malformed schema, and output collision.
- Selected existing comparisons in every family with reduced resamples (for example 100 E9/Stage2/E4 and 25 E8), explicitly marked `smoke=true` and never compared as if they were full 20,000/5,000 endpoints.
- Verify deterministic fields against stored records, reduced-RNG results against naive fixture references, chunk invariance, all margin rules, and the three outer endpoint-only verdict sets. Input hashes must remain unchanged.

### B3 — independent code review

Require `critical=0`, `major=0`. Review schema-first behavior, exact-p direction and tiny-p comparison, all three RNG/quantile engines, unequal-group statistics, original-vs-E9 method separation, outer replay exclusion, DE/GA identity, table mapping, and no-overwrite behavior. Errors return to B1.

### B4 — full stored-data audit with main-session monitoring

Run all 48 E9 per-example comparisons at 20,000 resamples; all applicable original Stage2/E4 summaries at 20,000 and original E8 summaries at 5,000; and the three outer endpoint/verdict checks. No decode and no threshold/margin changes. Do not silently reduce resamples or substitute outer records. Audit-script errors return to B1; discrepancies in existing results are preserved as findings. If memory/runtime makes the approved full replay unsafe, stop for a plan decision rather than claiming completion.

### B5–B7 — analysis and scope

- B5 independently checks the numerical findings and scientific claim strength, including the fact that the blanket E9 note “intervals cluster by template” is false for the transfer code and incomplete for endpoint-only outer rows.
- Expected anchors to verify, not assume: eight zero-discordance E9 rows (six 256-row subset rows, test s0 vs e3, gen s2 vs e3); outer s0 misses −0.5pp by 0.019031pp; test/gen halting-vs-e3 at margin 0 totals 4 non-inferior / 1 worse (gen s0) / 1 inconclusive (gen s1), while all six meet the primary −0.5pp criterion.
- Distinguish mechanical `[0,0]` LCB verdicts from scientific precision. The 256-row zero-event bound 1.163% does not establish a 0.5pp margin; the exact example-level test is not cluster-adjusted.
- B6 checks that only comment 5 and handoff of existing comment 1/2 claims are covered; no comment-3 conclusion, comment-4 guessing, fig1 edit, new holdout, or tuning. B7 approves entry into the Geiping original-paper cycle only if evidence and limitations are complete.

## B0 stop conditions checked

- Mapping is unique: **pass**.
- Outer fold is not being sent to B1 under a requirement to invent/replay missing outcomes: **pass**; it is explicitly endpoint-only.
- No new decode or test/gen tuning is required: **pass**.
- Comment 4 remains blocked and is not guessed: **pass**.
