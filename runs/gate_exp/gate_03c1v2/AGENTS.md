# runs/gate_exp/gate_03c1v2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

匹配固定基线的扩展阈值评估及逐样本记录。

## 关键内容

- `r2_baseline_matched.json` 增加 `em_diff_ci95`、`n_cell_reduction`、g2 样本状态和 one-stage 语义；最优固定深度依次为 3／3／1。
- `per_sample_seed0/1/2.jsonl` 每文件约 9.85 MB、84,525 行，记录 seed、cand、idx、d、em、em_fixed、N_tokens、N_cell。

## 后续工作约定

- 部分高阈值候选的 g2 状态为 `insufficient_samples`。引用候选时必须同时保留 CI 和样本充分性，不能只引用减算力比例。
- 大 JSONL 本轮只抽读 schema 和行数，未作全量逐条审计。
