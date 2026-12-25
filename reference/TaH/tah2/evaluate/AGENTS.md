# reference/TaH/tah2/evaluate

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 评估公共逻辑、本地／在线推理、worker 和评分目录。

## 关键内容

- 含 `common.py`、`local_eval.py`、`worker.py`、`matheval.py`、`codeeval.py`、`__init__.py`、`eval_configs/`。

## 后续工作约定

- 支持持久 worker、结果续评、迭代计数和吞吐统计，并会写结果及 EvalPlus 缓存；没有随树提供可复核的评估报告。
