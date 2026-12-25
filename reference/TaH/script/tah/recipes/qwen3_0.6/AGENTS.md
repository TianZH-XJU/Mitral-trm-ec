# reference/TaH/script/tah/recipes/qwen3_0.6

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Qwen3-0.6B 的 TaH 两阶段 SFT 和评估配置目录。

## 关键内容

- 含 `sft_tah_step1.yaml`、`sft_tah_step2.yaml`、`eval_tah.yaml`；decider hidden size 为 1024。

## 后续工作约定

- Step 2 的 `tah_model_path` 是 `/path/to/step1-model/epoch5` 占位符，数据路径也指向外部 `data/processed_data/...`；未填充前不能视为可直接运行配置。
