# reference/TaH/tah/evaluate/eval_configs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 评估数据集的路径、split 和字段映射配置目录。

## 关键内容

- `dataset_configs.json` 覆盖 AIME、GSM8K、MATH500、AMC、OlympiadBench、LiveCodeBench、HumanEval、MBPP、GPQA、ARC、Minerva、MMLU 等配置。

## 后续工作约定

- 部分条目指向外部 Hub，部分指向当前不存在的 `data/initial_data/eval/*.jsonl`；JSON 是配置不是数据本身，实际评估前必须逐项确认路径和 split。
