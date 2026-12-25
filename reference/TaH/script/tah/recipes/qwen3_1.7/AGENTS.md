# reference/TaH/script/tah/recipes/qwen3_1.7

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Qwen3-1.7B 的 TaH 两阶段 SFT 和评估配置目录。

## 关键内容

- 含 `sft_tah_step1.yaml`、`sft_tah_step2.yaml`、`eval_tah.yaml`；decider hidden size 为 2048。

## 后续工作约定

- Step 2 同样含 `/path/to/step1-model/epoch4` 占位符，且 train／eval 数据及基模型均需外部准备；本轮未验证检查点或数据是否存在。
