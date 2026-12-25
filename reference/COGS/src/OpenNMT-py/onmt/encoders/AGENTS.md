# reference/COGS/src/OpenNMT-py/onmt/encoders

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

编码器实现及注册目录。

## 关键内容

- 含 `encoder.py`、`rnn_encoder.py`、`cnn_encoder.py`、`transformer.py`、`ggnn_encoder.py`、`mean_encoder.py`、`audio_encoder.py`、`image_encoder.py` 及 `__init__.py`。

## 后续工作约定

- 文本以外的音频、图像和 GGNN 路径可能需要额外依赖及外部数据；当前目录不包含这些数据集，不能仅凭模块存在判断可运行。
