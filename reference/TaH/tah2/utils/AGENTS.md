# reference/TaH/tah2/utils

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 组件注册／序列化、数据预处理、稀疏掩码、数值和并行工具目录。

## 关键内容

- 含 `component_io.py`、`component_registry.py`、`data_prepare.py`、`fp32_ops.py`、`model_io.py`、`modeling.py`、`sparse_ops.py`、`tracker.py`、`vocab_parallel.py` 及空的 `__init__.py`。

## 后续工作约定

- `data_prepare.py` 默认可在数据旁生成 `.tah_cache` 并保存 memory-mapped 预处理数据；`tracker.py` 是运行时指标记录代码不是现成报告。只读勘察不应触发其生成。
