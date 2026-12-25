# reference/COGS/src/OpenNMT-py/onmt/modules

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

注意力、嵌入、复制机制、门控、归一化和损失等神经网络构件目录。

## 关键内容

- 包括 `global_attention.py`、`multi_headed_attn.py`、`embeddings.py`、`copy_generator.py`、`gate.py`、`weight_norm.py`、`sparse_activations.py`、`sparse_losses.py`、`source_noise.py` 等及 `__init__.py`。

## 后续工作约定

- 部分模块依赖可选的稀疏计算、音频／图像或旧版 PyTorch 特性；不能仅凭文件名判断当前环境可用。
