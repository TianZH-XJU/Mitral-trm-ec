# reference/COGS/src/OpenNMT-py/onmt/inputters

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

原始数据读取、字段／词表构建、数据集和迭代器目录。

## 关键内容

- 含 `inputter.py`、`datareader_base.py`、`dataset_base.py`、`text_dataset.py`、`image_dataset.py`、`audio_dataset.py`、`vec_dataset.py` 及 `__init__.py`。

## 后续工作约定

- 预处理会把数据序列化为 `.pt`；当前没有可直接用于这些 reader 的语料目录，执行前须准备合法数据并确认输出位置。
