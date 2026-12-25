# reference/TaH/script/tah/train

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH SFT 主入口目录。

## 关键内容

- `SFT_TaH.py` 读取 YAML、构建 `TaHForCausalLM` 和 Hugging Face Trainer，执行 Step 1／Step 2。

## 后续工作约定

- 会加载外部模型和数据，创建输出目录、保存 `training_config.yaml` 及 TaH 检查点，并可启用 DeepSpeed／W&B；本轮未执行。
