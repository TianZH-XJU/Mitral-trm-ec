# reference/TaH/tah2/minisgl/kernel/csrc/src

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

AOT 原生通信和 radix 比较源文件目录。

## 关键内容

- `pynccl.cu` 封装 NCCL communicator，`radix.cpp` 实现 CPU integer key 比较。

## 后续工作约定

- 依赖外部 NCCL、CUDA、DLPack／TVM FFI；许可和链接依赖需单独审查，不能仅凭上层 MIT 判断全部条件。
