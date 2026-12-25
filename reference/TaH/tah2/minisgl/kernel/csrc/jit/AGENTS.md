# reference/TaH/tah2/minisgl/kernel/csrc/jit

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

按需 JIT 编译的 CUDA kernel 源文件目录。

## 关键内容

- `index.cu` 负责索引／gathered copy，`store.cu` 负责 KV cache 写入。

## 后续工作约定

- 由上层 `index.py`、`store.py` 在首次使用时编译；本轮未执行构建，调用前须确认编译器和缓存位置。
