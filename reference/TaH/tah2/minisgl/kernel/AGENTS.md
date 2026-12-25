# reference/TaH/tah2/minisgl/kernel

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

原生 kernel 的 Python 包装及 JIT／AOT 加载目录。

## 关键内容

- 含 `index.py`、`pynccl.py`、`radix.py`、`store.py`、`utils.py`、`__init__.py`，以及 `csrc/`、`triton/`。

## 后续工作约定

- 通过 `tvm_ffi` 编译／加载 C++／CUDA，并链接 NCCL；首次调用可能产生构建缓存。本轮仅阅读包装代码，未调用。
