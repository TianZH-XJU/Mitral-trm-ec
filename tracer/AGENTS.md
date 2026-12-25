# tracer

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

可独立安装的 `tracer-halting` 1.0.0 公共包，导入名为 `tracer`，提供停算、调用审计、group bootstrap、深度转换、latent 轨迹、step-size 与 COGS 数据工具。

## 关键内容

- `halting.py`：策略、因果解码器、`TensorOps`、`GRUOps` 与 `CallAudit`。
- `bootstrap.py`、`transitions.py`、`latent.py`、`stepscale.py` 分别负责统计检验、预测转换、轨迹指标和步长策略。
- `data.py` 提供 COGS 读取、tokenization、词表、exact match 和 `VerbSkeletonGrouper`；`__init__.py` 声明子模块，不直接 re-export 全部 API。

## 后续工作约定

- 按 `from tracer import halting, bootstrap` 等子模块方式使用；修改前读取对应 docstring 和 `tests/test_tracer.py`。包不依赖 `src`，但 `GRUOps` 通过属性鸭子类型适配 `RecursiveSeq2Seq`，不适配根目录旧模型。
- `TensorOps` 的每个操作必须行独立，才能保证 gather／compute／scatter 与逐样本解码等价。审计恒等式为 base rows＝generated tokens、refine rows＝cell calls−generated tokens；`N_cell` 不是 FLOPs 或墙钟时间。
- 解码器要求 `max_extra >= 2`；`ForcedPolicy` 的语义仅为 e0、e1 或继续至 `max_extra`。停止阈值方向因信号而异，不能统一写成大于或小于。
- bootstrap 必须按完整 group 重采样；默认非劣效 margin `-0.005` 是分数单位。step-size 的特征统计应来自未修改更新并冻结，`stepscale` 本身不减少 refinement 调用。
- 盘点时发现 `decode_tokens()` 漏传必需 `eos`，以及 `audit=False` 时 `audit_passed` 不能区分未审计与失败等静态问题；后续修改前应重新核实当前源码，本轮未修复。
- 多处解码代码显式创建 CPU 张量，不能把安装 GPU 版 PyTorch 直接等同于已验证 GPU 支持。`tracer.data` 与 `src/data_cogs.py` 是独立实现，修改一方不会自动同步另一方。
