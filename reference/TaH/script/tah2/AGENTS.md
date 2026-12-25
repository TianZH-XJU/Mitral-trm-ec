# reference/TaH/script/tah2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 的数据、评估、训练和 recipes 入口容器。

## 关键内容

- 含 `data/`、`eval/`、`recipes/`、`train/`，没有直接文件。

## 后续工作约定

- 与 `script/tah/` 分属不同实现和依赖环境，不能混用入口或 YAML 假设。
