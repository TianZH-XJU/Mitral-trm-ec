# reference/pycma

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

CMA-ES 及相关数值优化算法的第三方 Python 包快照，盘点时 `cma.__version__` 为 4.5.0。

## 关键内容

- 含 `README.md`、`LICENSE`、`pyproject.toml`、`cma/`、`notebooks/`、`tools/`、CI 配置及 `setup-howto.py`；上游许可是 BSD 3-Clause。

## 后续工作约定

- 视为只读第三方边界，适配应在项目外层进行并保留许可。运行时主依赖 NumPy，绘图、统计检验和约束解跟踪另有可选依赖。
- `pyproject.toml` 引用当前不存在的 `README.rst`，打包前需核实；`setup-howto.py` 自述已被取代且引用快照外脚本，不是已验证流程。`cma_signals.in` 仅在显式配置 `signals_filename` 后生效。
