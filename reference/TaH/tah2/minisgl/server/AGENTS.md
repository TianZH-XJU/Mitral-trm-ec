# reference/TaH/tah2/minisgl/server

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

FastAPI／Uvicorn 服务、OpenAI 兼容接口和多进程启动目录。

## 关键内容

- 含 `args.py`、`api_server.py`、`launch.py`、`__init__.py`，会绑定端口、启动 scheduler／tokenizer 进程并加载模型。

## 后续工作约定

- 底层 `ServerArgs` 默认端口为 1919，而 `reference/TaH/bash/launch_server.sh` 默认使用 30080，后续必须以实际启动参数为准。README 还明确部分 completion 选项未实现。
