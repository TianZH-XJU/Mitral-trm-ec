# reference/COGS/src/OpenNMT-py/config

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

OpenNMT 训练配置示例目录。

## 关键内容

- `config-rnn-summarization.yml`、`config-transformer-base-1GPU.yml`、`config-transformer-base-4GPU.yml` 分别示例 RNN 摘要和 Transformer 单／四 GPU 训练。

## 后续工作约定

- 配置包含外部 `data/`、`exp/` 路径及检查点设置，不是可直接运行的 COGS 数据配置；使用前须替换并核实所有路径与硬件参数。
