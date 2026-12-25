# reproduce

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

不依赖完整实验管线的最小 CPU 复现入口，包含自训递归 GRU 和因果停算评估。

## 关键内容

- `README.md` 说明命令、参数、预期输出及 seed 2 的基准差异。
- `train_tiny.py` 默认使用 8,000 样本、8 epochs 的简化配方；`halting_eval.py` 比较 forced e0/e1/e3 与阈值停算，并用 forward hooks 审计真实调用。
- `output/` 和 `output_n8000/` 保存两组自训 checkpoint 与词表。

## 后续工作约定

- 仍依赖仓库的 `src/`、`tracer`、COGS 数据及 checkpoint，并非脱离仓库运行；命令默认从根目录执行。
- 简化训练不是完整的 24,155 样本、15 epochs 配方，低准确率不能直接与论文模型混比。
- `halting_eval.py` 始终相对 e3 做非劣效比较，而论文 seed 2 使用 e1 基准，因此 seed 2 的调用比和结论不能直接比较。
- 文档中的指标未在本轮复跑；评估默认打印结果，只有显式 `--out` 才写 JSON。
