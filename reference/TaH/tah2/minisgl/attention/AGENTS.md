# reference/TaH/tah2/minisgl/attention

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

推理引擎的 attention 后端抽象和 FlashInfer 实现目录。

## 关键内容

- 含 `base.py`、`fi.py`、`utils.py`、`__init__.py`。

## 后续工作约定

- 当前 build 的 `validate_attn_backend` 只接受 `auto`／`fi`，使用 FlashInfer、paged KV 和 CUDA graph 捕获，page size 限制为 1；不能假定存在其他后端。
