# reference/TaH/tah

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 第一代 Python 包的顶层导出目录。

## 关键内容

- 含 `__init__.py` 及 `evaluate/`、`model/`、`train/`、`utils/`，导出 `TaHConfig`、`TaHForCausalLM`、cache、deciders 和 losses。

## 后续工作约定

- README 警告 editable install 会缓存包布局，包结构变化后需重新安装，不能沿用过期的 import 状态；与 `tah2` 命名空间不能混用。
