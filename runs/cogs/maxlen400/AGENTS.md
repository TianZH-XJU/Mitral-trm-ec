# runs/cogs/maxlen400

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

长序列及 `maxlen400` 场景下的生成记录，用于检查 EOS、最大长度截断和序列匹配。

## 关键内容

- 共 12 个 `{R1|R2}_s{0|1|2}_e{0|3}.jsonl`，每文件 2,000 行；字段包括 `category`、`em`、`eos_reached`、`hit_max_len`、`gold_over200`、`pred_len`、`gold_len`。

## 后续工作约定

- 当前仅有 extra＝0 和 3，未见 extra＝1／2；不要擅自补齐或推断后者已运行。
- 目录没有 index 或汇总指标，不能仅凭现成报告判断通过与否。具体采样规则和完整配置需回查 `scripts/maxlen400_sensitivity.py` 及对应协议。
