# reference/pycma/cma/utilities

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

数学、通用容器和旧版 Python 兼容工具目录。

## 关键内容

- `math.py` 提供特征分解、`Mh` 数学辅助及统计检验；`utils.py` 提供字典、解集合、排序、rank 等工具；`python3for2.py` 处理 Python 2／3 兼容。

## 后续工作约定

- `python3for2.py` 是明确的遗留兼容模块，且 CI 对其有单独 lint 排除；不应在不了解上游兼容目标的情况下直接现代化改写。
