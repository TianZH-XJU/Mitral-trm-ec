# reference/TaH/tah2/minisgl/tokenizer

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Hugging Face tokenization、增量 detokenization 和 ZMQ worker 目录。

## 关键内容

- 含 `tokenize.py`、`detokenize.py`、`server.py`、`__init__.py`，需要外部 tokenizer 文件。

## 后续工作约定

- `detokenize.py` 注释标明部分逻辑 borrowed from SGLang 和 Hugging Face Transformers，后续应保留来源说明，不能自行断定许可范围。
