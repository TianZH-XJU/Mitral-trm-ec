# reference/TaH/tah2/minisgl

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

从 mini-sglang 派生并适配 TaH DUO／uniform checkpoint 的第三方推理引擎。

## 关键内容

- 含 `README.md`、独立 MIT `LICENSE`、`core.py`、`env.py`、入口文件，以及 attention、distributed、engine、kernel、kvcache、layers、llm、message、models、scheduler、server、tokenizer、utils 子目录。
- 独立许可是 Copyright 2026 sgl-project 的 MIT，不能套用 TaH 根 Apache 许可。

## 后续工作约定

- README 说明原生 kernel 首次使用会编译并缓存，需要 CUDA toolkit、`nvcc` 和 C++20 编译器；本轮未触发构建。外部 checkpoint 亦未提供。
- 该引擎会分配 GPU、加载或下载权重、启动进程和绑定端口，不能当作只读 Python 工具直接导入运行。
