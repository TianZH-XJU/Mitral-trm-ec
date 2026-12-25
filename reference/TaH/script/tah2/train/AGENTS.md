# reference/TaH/script/tah2/train

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 分布式训练入口及输出目录准备脚本目录。

## 关键内容

- 含 `SFT_TaH.py`、`prepare_output_dir.py`；主入口使用 torch-native FSDP2、DTensor TP／HSDP 和 NCCL。

## 后续工作约定

- 输出准备脚本会创建目录并复制 YAML，训练会写配置、日志和检查点。本轮未初始化分布式环境或训练。
