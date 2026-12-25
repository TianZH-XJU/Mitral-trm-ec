# reference/COGS/src/OpenNMT-py/onmt

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

OpenNMT 核心 Python 包，协调模型构建、选项、训练和各子模块。

## 关键内容

- 含 `__init__.py`、`opts.py`、`model_builder.py`、`train_single.py`、`trainer.py`，以及 `bin/`、`decoders/`、`encoders/`、`inputters/`、`models/`、`modules/`、`tests/`、`translate/`、`utils/`。
- `__init__.py` 确认版本为 1.1.1。

## 后续工作约定

- 训练代码会创建检查点目录并写日志，本轮未调用；修改前应同时检查内嵌版本与上游差异，不能假定没有 COGS 定制。
