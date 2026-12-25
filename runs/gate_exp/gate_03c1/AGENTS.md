# runs/gate_exp/gate_03c1

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

R2 固定深度基线及阈值策略扫描的早期版本。

## 关键内容

- `r2_fixed_baseline.json` 和 `r2_threshold_baseline.json` 记录固定深度与 `lr_pw`、`tau` 候选的 EM、`N_tokens`、`N_cell` 和 `continue_rate`。

## 后续工作约定

- 固定深度 0／1／3 的 EM 约 0.90–0.96，`N_cell` 随深度增加，呈准确率—计算量权衡。
- 与 `gate_03c1v2` 是不同版本产物，不应合并候选指标或混用 CI、g2 状态。
