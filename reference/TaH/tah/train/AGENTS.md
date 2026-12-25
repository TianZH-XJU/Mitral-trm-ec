# reference/TaH/tah/train

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 训练的数据整理、Trainer 和迭代指标日志目录。

## 关键内容

- 含 `data_collator.py`、`trainer.py`、`__init__.py`；collator 额外处理 `iter_count_labels`。

## 后续工作约定

- Trainer 定制 TaH 检查点保存和 `avg_iter_count`／`iter_decider_accuracy` 日志，会写模型和日志，本轮未执行。
