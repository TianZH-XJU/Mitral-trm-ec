# reference/TaH/tah2/minisgl/kernel/triton

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

服务侧 DUO prefill 的分块 paged Triton attention 目录。

## 关键内容

- `tah_duo_prefill_attn.py` 实现 iter≥1 的多 stream KV 可见性、ragged request 和 causal block bounds。

## 后续工作约定

- 依赖 Triton／CUDA 且 page size 为 1，本轮未运行；修改前应核对硬件和 kernel 假设。
