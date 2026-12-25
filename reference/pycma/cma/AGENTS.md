# reference/pycma/cma

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

pycma 主包，包含优化核心、约束、目标函数、日志及测试支持。

## 关键内容

- 入口与核心包括 `__init__.py`、`evolution_strategy.py`、`options_parameters.py`、`interfaces.py`、`wrapper.py`；另含采样、自适应、边界、约束、目标、日志和工具模块。
- 子目录 `more_algorithms/` 保存独立简化算法，`utilities/` 保存数学与兼容工具；包内另有 `LICENSE`。

## 后续工作约定

- 公共 API 经 `__init__.py` 集中导出，完整包依赖 NumPy。`s.py` 明确只是交互式快捷方式，不应用于稳定代码。
- `test.py` 是 doctest 测试入口，本轮仅阅读未运行；不要把源码中的示例输出当作当前测试报告。
