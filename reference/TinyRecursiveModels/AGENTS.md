# reference/TinyRecursiveModels

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

第三方 TRM 论文 “Less is More: Recursive Reasoning with Tiny Networks” 的训练、数据处理与 ARC 评估参考实现。

## 关键内容

- 含 `README.md`、`LICENSE`、`pretrain.py`、`puzzle_dataset.py`、requirements，以及 `config/`、`dataset/`、`models/`、`evaluators/`、`kaggle/`、`utils/`、`assets/`。
- 上游许可是 MIT；README 声明仓库已临时归档为只读，并说明代码基于 HRM 及 HRM Analysis。

## 后续工作约定

- 视为只读第三方边界，适配应放在项目外层，不直接修改上游实现；保留 MIT 和来源说明。
- `pretrain.py` 是 Hydra、CUDA 及可选分布式训练入口，会写 W&B 和 `checkpoints/`；checkpoint 只保存 `model.state_dict()`，不是完整优化器／EMA 恢复状态。
- README 的 ARC-AGI 指标未验证。`specific_requirements.txt` 中 `setuptools==80.9.0.scm==9.2.0` 写法异常，安装前须人工核实。
