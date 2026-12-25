# reference/TaH/tah2/minisgl/llm

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

离线 Python `LLM` 生成 API 目录。

## 关键内容

- `llm.py` 包装 Scheduler，支持字符串／token prompt、采样参数和流式 callback；`__init__.py` 提供包导出。

## 后续工作约定

- 会加载外部 checkpoint 并初始化 GPU 引擎，README 示例要求最后调用 `shutdown()`；本轮未调用。
