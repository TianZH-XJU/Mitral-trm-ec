# reference/TaH/tah2/minisgl/models

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

dense Qwen3／TaH Qwen3 模型定义、注册和权重加载目录。

## 关键内容

- 含 `base.py`、`config.py`、`qwen3.py`、`tah_qwen3.py`、`register.py`、`utils.py`、`weight.py`、`__init__.py`。

## 后续工作约定

- `ModelConfig.from_hf` 明确只接受 dense Qwen3；权重加载需要外部 `*.safetensors`，TaH 路径另需 `tah_config.json`、`input_updater.bin`、`iter_decider.bin`，当前均未随树提供。
