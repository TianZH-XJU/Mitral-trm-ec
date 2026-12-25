# reference/TinyRecursiveModels/evaluators

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

ARC-AGI 预测后处理、分布式投票和提交文件生成目录。

## 关键内容

- `arc.py` 反向还原增强、裁剪网格，汇总各 rank 预测，计算 `ARC/pass@K`，可写 `submission.json`。

## 后续工作约定

- 依赖 `identifiers.json`、`test_puzzles.json` 以及 `inputs`、`puzzle_identifiers`、`q_halt_logits`、`preds` 输出；修改模型时须保留这些字段及 pass@K 语义。
- 本轮未产生或验证评估指标。
