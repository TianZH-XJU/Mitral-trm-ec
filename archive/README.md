# Archive

Historical materials moved out of the active tree during the 2026-12 Cycle G/H
repository organization. Nothing was deleted; every file here is preserved as-is.

Layout:

- `2026-12_cycle_gh_organize/candidate_workspace/` — the Cycle H build
  workspace (`paper/acl/review_text_h/` as it stood when its contents were
  promoted to the canonical `paper/acl/main.tex` + `main.pdf`). Includes the
  intermediate build logs and page renders. Canonical files supersede it.
- `2026-12_cycle_gh_organize/incoming_figv2/` — the user-supplied figure
  bundle (`TRACER_revised_v2_bundle.zip` unpacked) whose
  `TRACER_revised_figure_block_v2.tex` became the current Figure 1.
- `2026-12_cycle_gh_organize/pre_cycle_backups/` — `_backup/` as found before
  the reorganization (referenced historically by
  `docs/review_text_e/closure_plan.md`; that reference now resolves here).
- `2026-12_cycle_gh_organize/debug_renders/` — aclpubcheck/page-debug PNG
  renders and error JSONs used during layout verification.
- `2026-12_cycle_gh_organize/stray_logs/` — stray one-off logs (`c2.log`,
  `n1.log`, `n2.log`).
- `2026-12_cycle_gh_organize/superseded_iterations/` — superseded smoke-audit
  and resource-gate iterations from Cycles E9/E10. The FINAL version of each
  series remains in place at `runs/gate_exp/supp/`
  (`review_e8_smoke_audit_v3.json`, `review_e9_smoke_audit_v6.json`,
  `review_e9_resource_*_v3.json`).

Active evidence (never archived): `runs/gate_exp/supp/e10_crossarch_official*`,
per-sample JSONLs, `e8_test_gen_baselines.json`, `e9_stats_sensitivity.json`,
`review_e10_latex_rows.json`, `scripts/e10_*.py`, `tests/test_e10_crossarch.py`,
`docs/review_crossarch_g_plan.md`, `docs/review_text_h*`,
`docs/review_text_h/promotion_record.json`.
