# reference/TinyRecursiveModels/config

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Hydra 预训练主配置入口。

## 关键内容

- `cfg_pretrain.yaml` 默认选择 `arch: trm` 和 ARC 评估器，定义数据路径、批大小、训练轮数、优化器、EMA 及检查点策略；`arch/` 存放模型配置。

## 后续工作约定

- 配置字段必须与 `pretrain.py` 的 `PretrainConfig`、动态模型加载和数据元数据保持一致。默认的 `data/arc-aug-1000`、运行时 `checkpoints/` 均不在本快照中。
