# reference/TaH/bash

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 训练、离线／在线评估和 server 启动的包装脚本目录。

## 关键内容

- 含 `sft_tah.sh`、`eval_offline.sh`、`eval_online.sh`、`launch_server.sh`。

## 后续工作约定

- 脚本会设置 `PYTHONPATH`、GPU／分布式参数，启动进程并写输出目录和日志；`sft_tah.sh` 还会检查 topology、创建目录并复制配置。本轮未执行，调用前须检查进程、端口和写入副作用。
