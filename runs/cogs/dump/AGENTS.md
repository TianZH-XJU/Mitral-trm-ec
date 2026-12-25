# runs/cogs/dump

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

R1／R2 原始生成结果目录，用于按 category 检查序列完全匹配、token 准确率、长度、EOS 和截断。

## 关键内容

- `index.json` 加 24 个 `{R1|R2}_s{0|1|2}_e{0|1|2|3}.jsonl`；每文件 21,000 行，合计约 548.3 MB。
- index 覆盖 2 模型×3 种子×4 extra 的完整矩阵，记录每文件 `n=21000`、SHA-256 和统一 `config_hash=ed03dcb4e5342e23`。

## 后续工作约定

- 记录含 `gold_tokens／pred_tokens`、`seq_em／token_accuracy`、`hit_max_len` 及 checkpoint／config hash；汇总见上级 `gen_final_results.json`。
- 应把 `index.json` 当作完整性清单。这是大型生成数据集，不适合手工编辑、直接全量转储或未经抽样分析就声称已逐条审核。
