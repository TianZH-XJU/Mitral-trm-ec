# reference/pycma/.circleci

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

CircleCI 2.0 的 Linux／Python 3.11 测试配置目录。

## 关键内容

- `config.yml` 创建 `testenv`，安装 NumPy／Matplotlib，运行 `cma.test`，缓存虚拟环境并声明 `test-reports` 制品。

## 后续工作约定

- 缓存键仍使用 `setup.py` 的 checksum，但当前根目录没有 `setup.py`，存在配置漂移；`test-reports/` 只是 CI 制品路径，不是本快照中的现有报告。本轮未触发 CI。
