# reference/TinyRecursiveModels/models

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

模型公共层、损失、稀疏 puzzle embedding、分布式更新和 EMA 目录，本身不含权重。

## 关键内容

- `layers.py` 提供 Attention、RoPE、SwiGLU、RMSNorm；`losses.py` 提供 Stablemax、ACTLossHead；另含 `sparse_embedding.py`、`ema.py`、`common.py` 和 `recursive_reasoning/`。

## 后续工作约定

- 损失头依赖模型的 carry、logits、halting logits 和 metrics 约定；稀疏更新依赖分布式 all-gather 及 buffer／parameter Roles，不能孤立替换。
