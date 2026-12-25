# runs/gate_exp/p1r

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

相邻深度预测转换及 benefit 标签分析。

## 关键内容

- `p1r_benefit_labels.json` 统计 preserve／repair／unresolved／harm，另含 gate0／gate1 的正例率、AUC、precision／recall 和 Brier。
- e0→e1 的 repair 约 5.17%–8.85%、harm 约 0.12%–0.25%；e1→e3 的 repair 和 harm 均更小。

## 后续工作约定

- gate0 正例率高达约 0.961–0.986，gate1样本仅 16–32；高 PR-AUC 和小样本指标应谨慎解释，不能直接外推因果收益。
