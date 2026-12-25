# reference/TaH/tah/model

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 选择性潜在迭代模型实现目录。

## 关键内容

- 含 `tah_config.py`、`tah_model.py`、`causal_cache.py`、`iter_decider.py`、`loss.py`、`utils.py`、`__init__.py`，包括 per-layer／per-iteration KV cache、LoRA wrapper、两种 decider 和损失。

## 后续工作约定

- README 所述 `tah_config.json`、`iter_decider.bin`、LoRA 检查点均未随树提供；token-by-token Python 后端面向研究，不是高吞吐 server。
