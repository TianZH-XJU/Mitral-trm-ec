# reference/COGS/src/OpenNMT-py/onmt/decoders

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

解码器实现及注册目录。

## 关键内容

- `decoder.py`、`cnn_decoder.py`、`transformer.py`、`ensemble.py`、`__init__.py` 支持 RNN、input-feeding RNN、CNN、Transformer 和 ensemble。

## 后续工作约定

- 属于内嵌 OpenNMT 实现；未与上游版本做差异比对，不能据此声称没有 COGS 定制。
