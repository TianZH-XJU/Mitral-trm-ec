# reference/TaH/tah2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 Python 包顶层及实现分区目录。

## 关键内容

- 含 `__init__.py` 及 `evaluate/`、`kernels/`、`minisgl/`、`model/`、`train/`、`utils/`。

## 后续工作约定

- 与 `tah/` 不是可互换的命名空间；应使用 TaH2 依赖和 `tah2.*` import。当前目录不包含模型权重。
