# reference/TaH/tah2/minisgl/scheduler

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

请求调度、prefill／decode／mixed iteration、KV 分配和 ZMQ I/O 目录。

## 关键内容

- 含 `scheduler.py`、`config.py`、`cache.py`、`prefill.py`、`decode.py`、`table.py`、`io.py`、`utils.py`、`__init__.py`。

## 后续工作约定

- 包含 DUO KV reserve、动态 preemption 和前缀缓存管理；默认 IPC socket 可位于 `/tmp`。这里是调度源码不是缓存 artifact 目录，本轮未启动服务。
