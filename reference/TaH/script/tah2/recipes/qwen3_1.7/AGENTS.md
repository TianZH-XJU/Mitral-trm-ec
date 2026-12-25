# reference/TaH/script/tah2/recipes/qwen3_1.7

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Qwen3-1.7B 的标准、固定循环和 TaH2 训练配方目录。

## 关键内容

- 含 `sft_base.yaml`、`sft_fixed.yaml`、`sft_tah.yaml`、`sft_tah_max4.yaml`、`sft_tah_max8.yaml`，分别覆盖单次、固定 loop-2 及 `max_iter` 2／4／8。

## 后续工作约定

- 主配方使用 DUO、Triton、online posterior labels 和动态 batch，数据指向外部 `data/1.7b/{train,eval}`。所述配方默认 `save_only_model: true`，续训前需按 README 检查优化器状态保存设置。
