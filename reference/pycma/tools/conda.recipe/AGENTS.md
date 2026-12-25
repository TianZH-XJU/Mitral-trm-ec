# reference/pycma/tools/conda.recipe

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

conda 包构建配方目录。

## 关键内容

- `meta.yaml` 声明 cma 4.5.0、NumPy／Matplotlib 运行依赖及 pip 安装构建；`conda_build_config.yaml` 列出 Python 2.7、3.9–3.14；`run_test.sh` 调用 `cma.test`。

## 后续工作约定

- `meta.yaml` 的源码路径为 `../../install-folder`，但该目录不存在于本快照，不能直接视为可构建 recipe。测试脚本同样仅被阅读，未执行。
