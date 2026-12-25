# reference/TaH/tah2/minisgl/utils

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

引擎的硬件、HF、日志、IPC、注册表和 Torch 工具目录。

## 关键内容

- 含 `arch.py`、`hf.py`、`logger.py`、`misc.py`、`mp.py`、`registry.py`、`torch_utils.py`、`__init__.py`。

## 后续工作约定

- `hf.py` 可以下载权重并写 Hugging Face 缓存，`mp.py` 使用 ZMQ／msgpack 和 IPC；本轮未触发下载或 socket 通信。
