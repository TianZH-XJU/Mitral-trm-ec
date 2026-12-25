# runs/gate_exp/p2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

GA、MGA、DE、11ES、sepCMA、fullCMA 的历史算法比较。

## 关键内容

- `p2_results.json` 使用 `budget=336`、`subset=400`、`pop=16`、`gens=20`、`outer_fold=4`，记录 inner fit、outer EM／差值、`N_cell` 比例、可行性和历史耗时。

## 后续工作约定

- 结果好坏与可行性混合，例如 seed 1 GA 不可行、seed 2 多项 `train_fit=10.0013`；没有统一最优算法。
- 必须逐项保留 `feasible_outer=false` 和异常 fit，历史 `time_s` 不作当前性能保证。
