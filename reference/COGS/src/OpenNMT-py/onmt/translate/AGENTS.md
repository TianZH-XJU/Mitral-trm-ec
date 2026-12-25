# reference/COGS/src/OpenNMT-py/onmt/translate

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

翻译、解码和翻译服务目录。

## 关键内容

- 含 `translator.py`、`translation.py`、`beam_search.py`、`greedy_search.py`、`decode_strategy.py`、`penalties.py`、`translation_server.py`、`process_zh.py`、`__init__.py`。

## 后续工作约定

- 推理会写预测文件，server 会暴露 HTTP 接口，均未执行。中文处理及服务路径应视为独立功能，而非 COGS 数据拆分。
