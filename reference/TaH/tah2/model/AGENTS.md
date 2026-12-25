# reference/TaH/tah2/model

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 循环模型、输入更新、迭代决策、online posterior 标签和损失目录。

## 关键内容

- 含 `tah_config.py`、`tah_model.py`、`tah_runtime.py`、`causal_cache.py`、`input_updater.py`、`iter_decider.py`、`iter_label.py`、`loss.py` 及空的 `__init__.py`。

## 后续工作约定

- 与第一代 `tah/model/` 的接口和训练方式不同；包含分布式 side-pass、posterior CE 标签和混合概率损失。检查点组件 `.bin` 和 `tah_config.json` 均需外部提供。
