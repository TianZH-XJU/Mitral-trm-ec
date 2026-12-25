# reference/TaH/tah2/train

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 数据 collation、动态 batch、原生训练循环、指标和 FSDP／TP 目录。

## 关键内容

- 含 `data_collator.py`、`dynamic_batch.py`、`loss_utils.py`、`simple_loop.py`、`simple_model.py`、`simple_runtime.py`、`tp.py`、`__init__.py`。

## 后续工作约定

- 动态长度统计可写 `.npy` 缓存，默认位置说明为 `~/.cache/tah_lengths`；分布式训练还会写检查点和日志。当前项目内未发现这些生成缓存，本轮也未创建。
