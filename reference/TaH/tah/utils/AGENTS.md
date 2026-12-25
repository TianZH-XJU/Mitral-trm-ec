# reference/TaH/tah/utils

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH SFT 数据预处理目录。

## 关键内容

- `data_prepare.py` 将 labeller 的 `real_token`、`mask`、`mismatch` 转为 `input_ids`、`labels`、`iter_count_labels`，并可从训练集再分 eval。

## 后续工作约定

- 前提是外部已生成可被 `load_from_disk` 读取的 Hugging Face Dataset；本目录不自带该数据，预处理可能写新文件。
