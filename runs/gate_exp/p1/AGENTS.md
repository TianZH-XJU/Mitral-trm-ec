# runs/gate_exp/p1

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

F0–F5 内部信号对后续收益预测能力的评估。

## 关键内容

- `p1_signal_eval.json` 含 ROC-AUC、PR-AUC、base rate、Brier 和不同预算下的 recall。
- F1_token 和 F5_combo 的 ROC-AUC 总体约 0.97–0.99；F4_hidden、F3_struct 明显不稳定或较弱。

## 后续工作约定

- 这些是信号排序指标，不是下游 gate 非劣效或因果收益的直接证明；引用时应保留种子、base rate 和样本背景。
