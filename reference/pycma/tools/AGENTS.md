# reference/pycma/tools

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

上游打包与分发辅助工具容器，仅含 `conda.recipe/`，不是算法工具集。

## 关键内容

- 没有通用运行时工具模块。

## 后续工作约定

- 算法辅助功能主要位于 `cma/optimization_tools.py` 和 `cma/utilities/`，不要误把本目录当作那些模块的替代入口。
