# reference/TaH/tah2/kernels

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 训练／推理用融合 attention kernel 和 HF 适配目录。

## 关键内容

- 含 `hf_adapter.py`、`tah_attention.py`、`tah_attention_decode.py`、`__init__.py`，实现迭代 prefill 和单 token decode 的 Triton 路径及 SDPA fallback。

## 后续工作约定

- 源码注释包含特定 head dimension／GPU 调优假设，当前未编译或验证；不能直接外推到其他硬件。
