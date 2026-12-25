# reference/TinyRecursiveModels/dataset

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

把 ARC、Sudoku、Maze 原始数据转换为训练所需 NumPy 数据集的脚本目录。

## 关键内容

- `build_arc_dataset.py` 处理本地 ARC JSON 及增强；`build_sudoku_dataset.py`、`build_maze_dataset.py` 从 Hugging Face 下载数据；`common.py` 定义元数据和二面体变换。
- 输出包括 `dataset.json`、`identifiers.json` 及 `<set>__<field>.npy`，供 `puzzle_dataset.py` 读取。

## 后续工作约定

- Maze／Sudoku 使用脚本式 `from common ...`，ARC 使用包式导入，README 调用方式也不同，不应未经验证统一改写。
- 运行构建脚本会下载或写数据，须先确认来源、许可、输出位置和授权。
