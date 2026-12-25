# src

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

完整实验管线使用的 SCAN／COGS 数据加载、基础与递归模型、训练评估及轨迹分析模块；未被 `pyproject.toml` 打包。

## 关键内容

- `data_scan.py`、`data_cogs.py`：数据读取、词表、padding、collate 与评估数据准备。
- `model_seq2seq.py`：GRU encoder、Bahdanau attention 和基础 seq2seq；`model_recursive.py`：共享 refinement、固定深度解码与多深度损失。
- `train.py`：通用训练与 free-running 评估；`trajectories.py`：teacher-forced 轨迹、四类转移和信号 AUC。

## 后续工作约定

- 目录没有 `__init__.py`，模块间多采用顶层导入；外部入口必须按现有脚本配置 import path，不能直接假定 `import src.model_recursive` 可工作。
- 递归模型约定总深度＝`1 + extra_loops`；`recursive_loss(mode="final")` 对应 R1，`mode="multi"` 对应 R2。常量名 `R1_ALPHAS` 的实际注释为 R2 权重，不能按名称推断用途。
- `data_cogs.py` import 时优先检查根 `data/cogs`，否则检查相对当前工作目录的 `reference/COGS/data`；`data_scan.py` 也依赖工作目录。移动入口前须核对数据路径。
- `split_dev()` 是随机行级划分，不满足按指令组隔离 dev 的协议；词表函数本身也不强制只用训练集，调用方必须保证数据边界。
- `tracer.transitions` 使用 `preserve`，本目录轨迹统计使用 `maintain`，跨模块汇总须显式映射；合并 split／seed 前先隔离 `(example_id, target_position)`。
- 通用 `train_epoch()` 不能直接假定能训练只有 `forward_depths()` 的递归模型；`record_teacher_forced()` 的 `max_extra` 也未实际传给模型。修改训练或轨迹代码前应追溯 `scripts/` 中的真实入口。
