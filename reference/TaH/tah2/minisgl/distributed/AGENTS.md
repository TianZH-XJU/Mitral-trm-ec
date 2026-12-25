# reference/TaH/tah2/minisgl/distributed

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

张量并行信息和分布式通信抽象目录。

## 关键内容

- 含 `impl.py`、`info.py`、`__init__.py`，提供 Torch distributed 与 PyNCCL 两种实现及 rank／size 管理。

## 后续工作约定

- 启用时会初始化多 GPU 通信，本轮未执行；修改前须确认分布式环境和 NCCL 依赖。
