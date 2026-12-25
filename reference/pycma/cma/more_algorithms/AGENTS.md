# reference/pycma/cma/more_algorithms

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

独立于主 `CMAEvolutionStrategy` 的简化算法实现。

## 关键内容

- `purecma.py` 是不依赖 NumPy 的最小化 CMA-ES，提供 `CMAES` 和 `fmin`；`compact_ga.py` 实现 `CompactGA`；`__init__.py` 说明子包边界。

## 后续工作约定

- 不要把 `purecma.CMAES／fmin` 与主包的 `CMAEvolutionStrategy／fmin2` 混为同一 API；修改主算法不会自动等价修改这些独立实现。
