# reference/TaH/tah2/minisgl/kvcache

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

KV pool 和 prefix cache 的接口及实现目录。

## 关键内容

- 含 `base.py`、`mha_pool.py`、`naive_cache.py`、`radix_cache.py`、`__init__.py`，支持 `naive` 和 `radix` 两种 prefix cache。

## 后续工作约定

- 这是运行时缓存算法的源码目录，不是已生成的缓存 artifact 目录；当前没有缓存数据可检查。
