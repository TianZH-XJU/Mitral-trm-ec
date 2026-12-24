# Review response audit plan (E8/E9)

Status: frozen before the new audit smoke run. This plan records an audit of existing results, not a new unsealing and not a new full model evaluation.

## Scope and data-use boundary

- Reviewer requests 1 and 2 are audited against commit `729b75c` (E8). Request 5 will be audited separately against `bc2dadf` (E9). Request 3 requires reading the original Geiping et al. paper in the later text cycle. Request 4 is deferred until the user supplies its text.
- `fig1` / the framework figure must not be changed.
- The official test and generalization splits were already opened and used on 2026-12-24. They are not a fresh holdout. No result in this audit may be described as a first unsealing or an untouched confirmation.
- The frozen top-1 thresholds remain 0.85 / 0.90. No threshold, stop probability, baseline, margin, or paper claim may be tuned on test or gen. If an audit finds a critical error, work returns to code review and the user must decide whether a new post-unseal replication is justified.
- Existing full-run files are read-only inputs. Every new output uses a new `review_` prefix. Existing uncommitted paper edits are preserved.

## Authoritative inputs

- `scripts/e8_test_gen_baselines.py`
- `runs/gate_exp/supp/e8_test_gen_baselines.json`
- `runs/gate_exp/supp/e8_test_gen_baselines_per_sample_{test,gen}_s{0,1,2}.jsonl`
- `data/cogs/{train,dev,test,gen}.tsv`
- `checkpoints/R2_s{0,1,2}.pt` and `checkpoints/vocab.json`
- `configs/cogs_manifest.json` and `docs/COGS_GEN_UNSEAL_CHECKLIST.md`

Provenance resolved before smoke:

- `core.autocrlf=true` and the `data/cogs` working files use CRLF. Their raw SHA-256 values match E8; after CRLF→LF normalization they match the manifest and Git blobs. The audit must check both forms rather than report a false data mismatch.
- `checkpoints/R2_s*.pt` is byte-identical to `runs/gate_exp/R2_s*.pt` and matches E8. `runs/cogs/R2_s*.pt` is a different training lineage whose hashes appear in section 9 of the older checklist; it must not be substituted for the E8 checkpoints.

No external download is needed for this E8 audit cycle. The Geiping original will be downloaded and read in the later request-3 text cycle.

## Frozen smoke protocol

Run from the repository root:

```bash
python scripts/e8_test_gen_baselines.py \
  --seeds 0 --splits test gen --n 32 --calib_n 1000 \
  --resamples 100 --random_repeats 1 \
  --out runs/gate_exp/supp/review_e8_smoke.json \
  --approval-note "Post-unseal audit smoke approved by the user; no tuning; existing full results remain authoritative"
```

The calibration count is deliberately the same as in the full run so that matched thresholds and random seed 0 are directly comparable. Smoke outputs use the new `review_e8_smoke` prefix and must not overwrite E8 files.

Acceptance criteria:

1. The command exits successfully and every reported forward-hook audit passes.
2. Both smoke per-sample files have 32 unique records and the expected policy schema.
3. For the same split, seed, line number, and policy, smoke exact-match bits and executed calls equal the corresponding records in the existing full-run JSONL. Calibration records must also agree. Any mismatch stops the audit and returns to step 1; scores are never used to tune the method.

## Full audit of stored E8 results

The independent audit script will check:

- raw working-tree data hashes against E8, CRLF→LF-normalized data hashes against the manifest and Git blobs, and checkpoint hashes against both E8 and the correct `runs/gate_exp` lineage;
- expected row counts, unique line ids, categories, groups, policy names, binary exact-match values, and positive integer call counts;
- all per-policy EM and call means, per-category means, paired EM differences, exact McNemar counts/p-values, and point call ratios recomputed from JSONL;
- the primary halting vs forced-e3 and halting vs forced-e1 bootstrap intervals with an independent implementation and the original 5,000 resamples;
- all summary verdicts at -0.5pp and 0pp;
- actual random/halting call ratios on each evaluated split. Stop-rate matching on train is not represented as exact call matching on test/gen;
- per-example correctness agreement between top-1 and margin gates. Stored JSONL does not contain predicted token sequences, so it cannot prove that complete predictions are identical.

Outputs are new files only:

- `runs/gate_exp/supp/review_e8_audit.json`
- `runs/gate_exp/supp/review_e8_smoke_audit.json`
- `results/review_e8_combined.csv`
- `results/review_e8_combined.md`

A critical mismatch is a failed audit, not a warning. Random call-ratio mismatch is reported as a limitation of the existing control, not silently repaired post hoc.

## Paper-claim checks for the analysis subagent

The analysis subagent must specifically check:

- the test/gen table caption's margin-0 wording against the stored `inconclusive` and `worse` verdicts;
- the interpretation of zero-width intervals and the 95% upper bound when there are zero discordant pairs;
- whether random halting is described as stop-rate matched or exactly call matched;
- whether “same predictions” is supported by stored correctness bits or requires predicted tokens;
- whether the abstract, dataset protocol, and results consistently state the -0.5pp margin and the already-used status of test/gen.

No paper text is changed during the code/smoke phase. Any correction is listed for the later reviewed text cycle.
