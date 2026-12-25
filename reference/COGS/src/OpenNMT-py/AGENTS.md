# reference/COGS/src/OpenNMT-py

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

COGS 实验使用的 OpenNMT-py 1.1.1，PyTorch 序列到序列／神经机器翻译框架。

## 关键内容

- 含 README、独立 MIT `LICENSE.md`、`setup.py`、requirements、`preprocess.py`、`train.py`、`translate.py`、`server.py`，以及 `available_models/`、`config/`、`docs/`、`onmt/`、`tools/`。
- README 写 PyTorch 1.4，`requirements.txt` 锁定 1.5.0，`setup.py` 写 `torch>=1.4.0`；当前树中未见数据集或 `.pt` 模型。

## 后续工作约定

- 不能假设当前环境兼容该旧版依赖。训练、推理和 server 会写文件、加载模型或监听网络，未经验证不得直接运行。
- 目录中的加密部署材料仅按名称识别，未解密；不得复制、提交或公开任何敏感值。
