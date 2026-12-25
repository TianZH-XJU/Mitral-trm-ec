# reference/TaH/tah2/minisgl/message

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

frontend、tokenizer、scheduler 之间的消息模型和序列化目录。

## 关键内容

- 含 `backend.py`、`frontend.py`、`tokenizer.py`、`utils.py`、`__init__.py`；消息携带 request、token、完成状态和 iteration count 等元数据。

## 后续工作约定

- 序列化目前明确只支持一维 tensor，不是数据集存储格式；修改消息结构时须同步各进程边界。
