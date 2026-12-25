# reference/TaH/tah2/minisgl/layers

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

推理模型的基础神经网络算子目录。

## 关键内容

- 含 `activation.py`、`attention.py`、`base.py`、`embedding.py`、`linear.py`、`norm.py`、`rotary.py`、`__init__.py`。

## 后续工作约定

- 包含 TP linear／embedding、FlashInfer RMSNorm、RoPE 和激活；依赖 Torch、FlashInfer 及原生 indexing，不是独立模型文件。
