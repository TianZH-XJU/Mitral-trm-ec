# reference/TaH/script/tah/evaluation

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 多后端、多任务评估 CLI 目录。

## 关键内容

- `eval.py` 调用 `tah.evaluate.allocate_gpus_and_run_jobs`，支持 `hf`、`sglang`、`tah` 后端、数据切片和 GPU 作业划分。

## 后续工作约定

- 脚本会写评估结果，且 `del_job_dir` 默认可能清理作业目录；本轮未执行，调用前必须检查清理参数和输出位置。
