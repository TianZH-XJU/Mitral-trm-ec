# reference/TaH/tah2/minisgl/kernel/csrc/include/minisgl

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

NCCL、tensor 和 CUDA 工具头文件目录。

## 关键内容

- 含 `LICENSE.txt`、`nccl227.h`、`tensor.h`、`utils.h`、`utils.cuh`、`warp.cuh`；`nccl227.h` 声明 NCCL 2.27.1 接口。

## 后续工作约定

- 头文件不是 NCCL 二进制。`LICENSE.txt` 保留 NVIDIA 版权／许可条件，并提及 NVIDIA Tools Extension SDK（NVTX）；后续分发必须保留该独立通知。
