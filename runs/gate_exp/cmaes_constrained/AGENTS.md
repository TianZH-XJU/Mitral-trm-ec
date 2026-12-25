# runs/gate_exp/cmaes_constrained

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

17 维、feasibility-first 的约束 CMA-ES 搜索记录。

## 关键内容

- `cmaes_constrained_results.json` 使用 `em_margin=-0.005`，记录可行状态、每代最优可行值、theta 和验证区间。
- `best_feasible` 出现在 gen 39，记录 `lcb=-0.004645`、`ncell_norm=0.583783`；三种子验证 EM 差均为负。

## 后续工作约定

- seed 1 的 EM 差 95% CI 跨零，其余两段为负；可行不等于所有种子均通过非劣效判定，不能只报告计算量下降。
