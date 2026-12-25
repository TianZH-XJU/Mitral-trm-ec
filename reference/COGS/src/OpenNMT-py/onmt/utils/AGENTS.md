# reference/COGS/src/OpenNMT-py/onmt/utils

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

训练和推理的通用支持代码目录。

## 关键内容

- 含 `alignment.py`、`cnn_factory.py`、`rnn_factory.py`、`distributed.py`、`earlystopping.py`、`logging.py`、`loss.py`、`misc.py`、`optimizers.py`、`parse.py`、`report_manager.py`、`statistics.py` 及 `__init__.py`。

## 后续工作约定

- `report_manager.py` 和 `statistics.py` 是运行时 accuracy、perplexity、cross-entropy 及 TensorBoard 日志代码，不是已保存的实验报告；当前未发现对应本地指标日志。
