# reference/TaH/script/tah/recipes

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 训练／评估 YAML 的选择入口和说明目录。

## 关键内容

- 含 `README.md`、`accelerate_configs/`、`qwen3_0.6/`、`qwen3_1.7/`、`qwen3_1.7_1gpu/`。

## 后续工作约定

- README 要求按基模型选择目录并匹配 hidden size；Step 1 使用 oracle 标签训练 LoRA，Step 2 训练 MLP iteration decider。配置引用外部数据和检查点，不是自包含实验。
