# reference/TaH/script/tah2/data

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH2 数据再生、assistant token 监督构建和 tool rollout 脚本目录。

## 关键内容

- 含 `regenerate.py`、`tool_rollout.py`，需要外部 Qwen3-8B／32B 服务、Hugging Face 数据及网络，并会写再生数据。

## 后续工作约定

- README 文档化的 `data/1.7b`、`data/4b`、`data/8b` 及 train／eval 样本数均未随树提供或独立核验。数据源包括数学、代码、科学和 tool calling 数据，使用前须分别确认许可。
