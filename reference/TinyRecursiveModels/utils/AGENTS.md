# reference/TinyRecursiveModels/utils

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

配置驱动的动态加载辅助目录。

## 关键内容

- `functions.py` 的 `load_model_class()` 按 `模块@类名` 导入模型、损失或评估器，`get_model_source_path()` 用于训练时记录源码位置。

## 后续工作约定

- 移动目录、重命名模块或类都必须同步修改 YAML；导入依赖 `TinyRecursiveModels` 根目录位于 Python 导入路径中的既有约定。
