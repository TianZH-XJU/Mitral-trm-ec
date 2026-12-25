# reference/COGS/src/OpenNMT-py/onmt/bin

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

OpenNMT 命令行入口目录。

## 关键内容

- 含 `preprocess.py`、`train.py`、`translate.py`、`server.py`、`average_models.py`、`release_model.py` 及空的 `__init__.py`。

## 后续工作约定

- `setup.py` 将这些入口注册为 `onmt_*` 控制台命令。预处理／训练会写 artifact，server 会加载模型并监听网络，均未执行。
