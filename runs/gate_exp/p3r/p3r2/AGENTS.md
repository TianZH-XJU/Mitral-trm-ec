# runs/gate_exp/p3r/p3r2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

J4 联合策略搜索及 J0–J3 控制组目录。

## 关键内容

- 含两个 manifest、三份 controls 和九组 J4 final／partial JSON；run `1793853114` 的三种子、三算法最终文件均记录 `budget_used=336`。

## 后续工作约定

- 文件中的 `train_best_em` 和训练 ratio 不是 outer 结果；partial 普遍记录 320 eval，`1793853000` 只有 manifest。
- 外层非劣效判断应读取 `p3r3`，不能将 partial 与 final 的快照值混用。
