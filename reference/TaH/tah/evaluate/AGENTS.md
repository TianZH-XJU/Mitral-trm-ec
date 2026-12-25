# reference/TaH/tah/evaluate

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 数据集标准化、推理后端、多作业评估和评分目录。

## 关键内容

- 含 `backends.py`、`datasets.py`、`jobs.py`、`matheval.py`、`codeeval.py`、`__init__.py`、`eval_configs/`，支持 HF、SGLang 和 TaH 后端。

## 后续工作约定

- 评估会写 per-job／汇总 CSV／JSON；数学评分使用 `math_verify`，代码评分使用 EvalPlus。外部基准和执行缓存不是本目录自带数据，本轮未执行。
