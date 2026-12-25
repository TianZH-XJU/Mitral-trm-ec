# reference/TaH/script/tah/playground

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 推理演示目录。

## 关键内容

- `inference_example.py` 加载 `nics-efc/TaH-plus-1.7B`，生成文本并按 token 着色显示迭代次数。

## 后续工作约定

- 默认模型是外部 Hugging Face 检查点，不是本地已提供模型；演示需要 GPU 和外部下载，本轮未执行。
