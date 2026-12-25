# data/cogs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

COGS train／dev／test／gen 四个 TSV 工作文件，供 `src/data_cogs.py` 优先读取。

## 关键内容

- `train.tsv`、`dev.tsv`、`test.tsv`、`gen.tsv` 是无表头、三列文件：英文句子、逻辑形式、类别标签。
- `configs/cogs_manifest.json` 记录行数分别为 24,155、3,000、3,000、21,000，并保存各文件 SHA-256。

## 后续工作约定

- `results/cogs_split_overlap_report.json` 记录两两输入及配对重叠均为 0，但本轮未独立重算；上游 COGS 根许可是 MIT，具体数据再分发范围仍需核对。
- 数据使用状态存在时间线差异：较早协议称 test／gen 封存，较新解封记录和 E8 日志显示已评估使用。后续须先核对最新批准台账，不能把已用集当作全新确认集。
