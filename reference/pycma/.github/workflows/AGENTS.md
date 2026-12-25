# reference/pycma/.github/workflows

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

GitHub Actions 安装、静态检查和测试流程配置。

## 关键内容

- `python-package.yml` 覆盖 Python 3.9–3.14，安装当前包后执行关键 Flake8 检查、Ruff 和 `python -m cma.test`。

## 后续工作约定

- 这只是上游工作流配置，未在本地执行。其 Python 矩阵与 `cma/__init__.py` 的测试说明及 conda recipe 矩阵并不完全一致，不能声称所有配置支持完全相同的 Python 版本。
