# runs/gate_exp/gate_results

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

R1／R2 六个模型—种子组合的 gate confirm 历史结果。

## 关键内容

- `gate_confirm_results.json` 含 validation／confirm、EM、`N_cell`、`N_tokens`、CI、group-balanced 指标和耗时。

## 后续工作约定

- 六个 confirm 的 gate EM 均低于固定深度对照，`em_diff_ci95` 均为负区间；R1 的 gate `N_cell` 反而高于固定对照，R2 则低于固定对照。
- 该文件没有显示 gate 的准确率收益，R1 还同时增加计算量；不得表述为 gate 已验证有效。
