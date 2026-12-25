# reference/TaH/tah2/minisgl/engine

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

模型加载、KV／page table 初始化、采样、CUDA graph 和 DUO prefill 目录。

## 关键内容

- 含 `config.py`、`engine.py`、`graph.py`、`sample.py`、`tah_duo_prefill.py`、`__init__.py`。

## 后续工作约定

- 会分配 GPU 内存、加载或下载权重、捕获 graph 并记录迭代计数；DUO 对额外迭代 KV table 和 page size 有特定约束，不是只读推理模块。
