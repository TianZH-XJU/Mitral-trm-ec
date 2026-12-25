# reference/TaH/tah2/evaluate/eval_configs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 基准数据集配置目录。

## 关键内容

- `dataset_configs.json` 包含 GSM8K、MATH500、AMC23、OlympiadBench、AIME25／26、HumanEval、MBPP 的 prompt、字段和路径映射。

## 后续工作约定

- 多项数据指向外部 Hub 或 `TaH-plus/eval_science_code/...`，并非本地文件。split 不能一概假设为 test，例如 `aime25` 明确配置 `split_name: train`。
