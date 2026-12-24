# Audit amendment 1 (after A3 code review)

This amendment records a correction to the audit acceptance logic. It does not change E8, any threshold, any result file, the framework figure, or the paper. The original frozen plan and the original failed `review_e8_smoke_audit.json` are retained as history.

## Review outcome

Return to step 1 was required for two major audit bugs, not because the existing E8 full run was shown to be invalid:

1. The smoke gate incorrectly required exact cross-batch equality for `random_matched_0`. Full E8 uses batches of 64 and the smoke split has 32 rows. `RandomPolicy` draws from a shared generator in active-row order, so the same seed does not map the same random draws to the same line/token/gate under a different batch composition.
2. The p-value comparison used `abs_tol=1e-12`, which could accept a stored zero for a tiny nonzero p-value. Probability comparisons now use `rel_tol=1e-10, abs_tol=0`; zero must match zero exactly.

The review found no critical defect in the existing E8 results. The random control remains auditable as a fixed-probability, training-stop-rate-matched control. It is not an exact test/gen iso-call control.

## Revised smoke acceptance

- The seven deterministic policies (`forced_e0`, `forced_e1`, `forced_e3`, `halting`, `gate0_only`, `entropy_matched`, `margin_matched`) must still match the full records exactly in both EM bits and calls, with matching calibration and metadata.
- Random-policy EM and call differences are reported separately as informational cross-batch comparisons. They are not deterministic failures and are not asserted to be invariant. Random schema and hook-audit flags are still checked.
- The original smoke outputs are reused; no new decode is needed to regenerate the comparator report. The corrected report uses the new prefix `review_e8_smoke_audit_v2.json`; the original failed report is not overwritten.
- Regression tests cover both directions: a random-only call difference does not trigger deterministic failure, while a deterministic call difference does.

## Additional corrections

- Per-sample JSONL paths now derive from the supplied summary path and stem, preventing a custom summary from being mixed with default JSONL files.
- The audit scope note now states explicitly that `audit_e8_review.py` does not load a model or replay decoder/hooks. Decoder/hook replay belongs only to the separate E8 smoke command. Independent bootstrap replay remains limited to primary halting comparisons.
- `checkpoints/vocab.json` and `runs/gate_exp/vocab.json` are hashed and compared. Both are `b7fcff5f852445a4a05da0e13eb4fed4da102df8923f5ac161db3bf90f15c14c`.
- Tiny-p regression coverage and summary-path binding coverage were added to `tests/test_audit_e8_review.py`.

## Unchanged boundaries

No full E8 rerun is authorized by this amendment. Test/gen remain already-used splits. No exact call-matching claim may be made for the random baseline on test/gen. Existing paper edits and `fig1` remain untouched, and reviewer request 4 remains deferred.
