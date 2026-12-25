# reference/TaH/script/tah2/eval

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 离线／在线评估、代码评估和 mini-sglang server 启动脚本目录。

## 关键内容

- 含 `eval_offline.py`、`eval_online.py`、`eval_code.py`、`launch_minisgl_server.py`。

## 后续工作约定

- 脚本会下载模型／数据、写 CSV／JSON、支持断点续评并记录迭代和吞吐指标；EvalPlus 路径会执行生成的代码。server launcher 在显式启用相关选项时可终止占用端口的进程，本轮均未执行。
