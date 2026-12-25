# reference/TaH/script/tah/recipes/qwen3_1.7_1gpu

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Qwen3-1.7B 的单 GPU 低预算 SFT 变体配置目录。

## 关键内容

- 含 `sft_tah_step1.yaml`、`sft_tah_step2.yaml`。

## 后续工作约定

- README 说明其使用 `max_length: 4096`、梯度累积 4、`report_to: none` 和 `/tmp/tah_run/`；Step 2 默认引用外部模型或需填入本地 Step 1 路径。会写 `/tmp`，本轮未执行。
