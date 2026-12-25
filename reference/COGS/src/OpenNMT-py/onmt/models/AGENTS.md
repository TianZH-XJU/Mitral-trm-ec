# reference/COGS/src/OpenNMT-py/onmt/models

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

通用 encoder–decoder 模型及检查点保存目录。

## 关键内容

- 含 `model.py`、`model_saver.py`、`sru.py`、`stacked_rnn.py`、`__init__.py`；`NMTModel` 组合编码器和解码器。

## 后续工作约定

- 模型保存会写文件，当前没有相应训练检查点可供检查；不要把模型定义文件当作已训练权重。
