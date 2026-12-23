# Experiment map

Which script produced which output, and where the result appears in the paper.
Run every script from the repository root. Scripts are listed by stage.

Stages 2 and 3 operate on frozen checkpoints; the `configs/` manifests fix
the data files and splits (with SHA-256 checksums) so that a rerun reads the
same examples in the same order.

How this map was built: the "Output" column was checked by searching the
scripts for the file names they write. The "Paper" column links each output
to the table that reports its numbers; it is a guide, and a few rows group
several scripts whose outputs feed one table.

Legend for the last column: the table or figure of `paper/acl/main.tex`, or
"report" for a result that is summarized in `docs/` only.

## Stage 1: SCAN baselines

| Script | Output | Paper |
| --- | --- | --- |
| `train_baselines.py` (root), with `data.py`, `model.py`, `evaluate.py` | `results/`, `runs/stage3/`, `runs/*.csv` | superseded; background only |
| `scripts/check_data.py`, `scripts/build_scan_manifest.py` | `configs/scan_manifest.json`, `results/scan_inventory.csv` | report |

## Stage 2: recursive GRU on COGS and causal halting

| Script | Output | Paper |
| --- | --- | --- |
| `scripts/build_cogs_manifest.py`, `scripts/freeze_gate_split.py` | `configs/cogs_manifest.json`, `configs/gate_split.json` | protocol |
| `scripts/train_gate_base.py`, `scripts/run_cogs_multiseed.py` | `runs/gate_exp/R1_s*.pt`, `R2_s*.pt` (the released checkpoints), `runs/gate_exp/vocab.json` | Table 1 (GRU) |
| `scripts/run_cogs_gen_eval.py`, `scripts/dump_gen_predictions.py` | `runs/cogs/` | report |
| `scripts/gate_gen_trajectories*.py`, `scripts/p1_gen_token_traj.py` | `runs/gate_exp/traj*/` | protocol |
| `scripts/p1_signal_eval.py`, `scripts/gate_signal_diag*.py` | `runs/gate_exp/p1/` | report |
| `scripts/p1r_benefit_labels.py` | `runs/gate_exp/p1r/p1r_benefit_labels.json` | Introduction (87–91 % stable, 5–9 % repaired) |
| `scripts/gate_threshold_baseline*.py` | `runs/gate_exp/gate_03c1*/` | report |
| `scripts/gate_cmaes_*.py`, `scripts/gate_fit_and_eval.py`, `scripts/run_gate2_*.py`, `scripts/run_phase1_gate1.py` | `runs/gate_exp/cmaes*/`, `gate_results/` | superseded searches |
| `scripts/p2_algorithm_comparison.py`, `scripts/p2_token_policy_core.py` | `runs/gate_exp/p2/` | report |
| `scripts/p2r_causal_decoder.py` (decoder), `scripts/p2r0_*`, `scripts/p2r1_pilot.py`, `scripts/p2r_causal_frontier.py` | `runs/gate_exp/p2r/` | protocol of the causal halting decoder |
| `scripts/verify_batched.py`, `scripts/verify_reconstruction.py`, `scripts/test_train_inference_equiv.py`, `scripts/maxlen400_sensitivity.py` | `runs/gate_exp/p2r/` | robustness checks |
| `scripts/halting_lib.py` | library used by the scripts of stage 3 | — |

## Stage 3: cross-architecture study

| Script | Output | Paper |
| --- | --- | --- |
| `scripts/stage2_crossarch_manifest.py` | `runs/gate_exp/stage2/crossarch_eval_manifest.json` | the common 256-example sample |
| `scripts/stage2_gru_eval.py`, `scripts/stage2_rnn_eval.py`, `scripts/stage2_t1_eval.py` | `runs/gate_exp/stage2/{gru,rnn,lstm,t1}_eval_s*.json` | Table 2 (depth), Table 3 (halting), Figure 2, Figure 3 |
| `scripts/stage2_arch.py` | Vanilla RNN, LSTM and Transformer checkpoints and their evaluation runs | Table 1 |
| `scripts/stage2_rnn_lstm.py` | recursive Vanilla RNN and LSTM model definitions | Table 1 (Vanilla RNN, LSTM) |
| `scripts/e6_transformer_pilot.py` | recursive Transformer pilot | Table 1 (Transformer) |
| `scripts/stage2_mamba.py`, `scripts/stage2_mamba_latent.py` | `runs/gate_exp/stage2/mamba*` | Table 1 (Mamba), Table 5 note |
| `scripts/stage2_runtime_audit.py` | `runs/gate_exp/stage2/runtime_audit.json` | Section 5.2 (forward-hook audit) |
| `scripts/stage2_runtime_benchmark.py`, `scripts/stage2_t1_wallclock.py`, `scripts/stage2_t1_batch_benchmark.py`, `scripts/e3_wallclock_batching.py` | `runtime_benchmark.json`, `t1_wallclock.json` | Table 4 |
| `scripts/stage2_latent_crossarch.py`, `scripts/stage2_latent_figure.py` | `crossarch_latent/` (summaries, checkpoints, figure) | Table 5, Figure 1(b) |
| `scripts/p3r_core.py` (step-size decoder), `scripts/p3r0_collect_trajectories.py` | `runs/gate_exp/p3r/p3r0/`, `feat_stats_s*.json` | Section 3 (step-size policy) |
| `scripts/stage2_core.py`, `scripts/stage2_arch.py`, `scripts/p3r1_evolutionary_search.py`, `scripts/stage2_serial.py` | `runs/gate_exp/stage2/stage2_*_oseed*.json` | Table 6 |
| `scripts/stage2_optimizer_summary.py` | `runs/gate_exp/stage2/optimizer_summary.json` | Table 6 |
| `scripts/stage2_alpha_confirm.py`, `scripts/p3r3_confirm.py` | `runs/gate_exp/stage2/alpha_confirm.json`, `p3r/p3r3/` | Table 7 |
| `scripts/stage2_transfer_summary.py`, `scripts/e5_stepsize_diagnostics.py`, `scripts/e5b_seed0_decomposition.py` | `runs/gate_exp/stage2/transfer_summary.json` | Table 8 |
| `scripts/p3r2_joint_controller.py`, `scripts/p3_variable_structure.py` | `runs/gate_exp/p3r/p3r2/`, `p3/` | report |
| `scripts/p4_multiobjective.py`, `scripts/p5_loco_validation.py` | `runs/gate_exp/p4/`, `p5/` | report |
| `scripts/e1_threshold_sweep.py`, `scripts/e2_readout_comparison.py` | `runs/gate_exp/supp/` | Section 4.3 (threshold and signal sweep) |
| `scripts/e4_dev_confirmation.py` | `runs/gate_exp/supp/e4_dev_confirmation.json` | Table 9 |
| `scripts/e7_beam.py` | `runs/gate_exp/supp/` | report |
| `scripts/stage2_tiny.py` | smaller variants, control experiment | report |

## Cross-checks

| Script | Checks |
| --- | --- |
| `scripts/wrapup_consistency_audit.py` | result files against each other |
| `scripts/manuscript_consistency_audit.py` | numbers printed in `paper/legacy_v0/acl/main.tex` against the result files (written for the first manuscript) |
| `reproduce/halting_eval.py` | the released GRU checkpoints against the paper's dev-set table, through the `tracer` package |

## Utilities

| Script | Purpose |
| --- | --- |
| `scripts/_build_zh.py` | generate the Chinese version of the paper from `paper/acl/main.tex` |
| `scripts/visual_layout_check.py` | programmatic layout check of a compiled PDF |
| `scripts/check_env.py`, `scripts/retrain_and_repro.py` | environment report; retraining with checkpoint hashes |
| `scripts/download_all_data.sh` | download the datasets |
| `scripts/supp_figures.py` | figures of the first manuscript |
| `scripts/_tmp_*.py` | scratch scripts kept for the record |
