# runs/gate_exp/cmaes

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

16 维 CMA-ES pilot 搜索记录。

## 关键内容

- `cmaes_pilot_results.json` 记录 `lambda=0.5`、`pop=20`、`maxiter=40`、`seed=0`、`sigma0=0.8`，以及每代 best fitness、theta 和三种子验证结果。
- 验证相对固定深度的 `em_diff` 为 −0.04058／−0.02692／−0.04389，同时 `N_cell` 减少约 74.20%／73.86%／47.84%。

## 后续工作约定

- 准确率损失不能省略；不要把低 `N_cell` 单独解释为有效策略，也不要把 pilot 当作最终确认。
