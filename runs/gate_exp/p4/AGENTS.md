# runs/gate_exp/p4

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

NSGA2 与 MODE 的多目标前沿实验。

## 关键内容

- `p4_results.json` 使用 `budget=336`，记录 inner frontier、可行数量、hypervolume、outer points 和最优可行 outer 点。

## 后续工作约定

- 文件中同时出现 `best_outer_feasible=null` 和多组负 EM 差值，没有统一获胜算法；引用前沿时必须同时保留可行性和外层退化情况。
