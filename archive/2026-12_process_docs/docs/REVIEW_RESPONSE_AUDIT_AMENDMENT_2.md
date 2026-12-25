# Audit amendment 2 (after A3 re-review)

This amendment preserves amendment 1 and the v1/v2 reports while closing the remaining audit-gate issue. It does not change E8, decode text, tune a threshold, edit the paper, or touch `fig1`.

## Schema before numerical comparison

The second review found that a missing or malformed random policy could be downgraded to an informational warning. The comparator now validates both record schemas before comparing any values:

- Missing policies, extra policies, non-object `pol`, malformed `[EM, calls]` pairs, non-binary EM, and non-positive/non-integer calls are deterministic failures for either smoke or full records.
- Only when both schemas are valid can random EM/call differences be reported as informational cross-batch differences.
- Smoke records are checked against the eight policies in the smoke summary. Full records are checked independently against the ten policies in the full summary, so the two additional full-run random repeats are not falsely treated as extras.
- Regression tests now cover a missing random policy, a malformed random call count, a random-only numerical difference, and a deterministic **call-only** difference (`[1,2]` → `[1,3]`, with EM unchanged).

The corrected smoke report uses the new prefix `review_e8_smoke_audit_v3.json`. The original failed v1 report and the first corrected v2 report remain unchanged.

## Pinned vocabulary provenance

Vocabulary checking now includes four independent references rather than only comparing two working copies:

- `checkpoints/vocab.json`
- `runs/gate_exp/vocab.json`
- the `HEAD` Git blob
- the `729b75c` E8 Git blob

All four have SHA-256 `b7fcff5f852445a4a05da0e13eb4fed4da102df8923f5ac161db3bf90f15c14c`, which is also pinned in the audit script.

## Boundaries

No full E8 rerun or new decode is needed. Existing test/gen results remain already-used data. Random controls remain training-stop-rate matched, not exact test/gen iso-call controls. Reviewer request 4 remains deferred.
