# reference/TaH

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

第三方 Think-at-Hard（TaH）及 TaH2 自适应循环 LLM 的训练、评估和推理代码快照。

## 关键内容

- 含 `README.md`、`LICENSE`、`pyproject.toml`、`bash/`、`resource/`、`script/`、`tah/`、`tah2/`；TaH 自身许可是 Apache-2.0。
- README 要求 TaH 使用 Python 3.10，TaH2 使用 Linux／Python 3.12／CUDA，依赖版本不同；当前没有 `data/`、`models/`、`output/` 或虚拟环境目录。

## 后续工作约定

- 应分环境理解两个代际，不能混用入口、YAML 或 import。除本目录说明外视为只读第三方边界，适配放在项目外层并保留许可。
- README 所述 accuracy-compute slope、峰值提升、迭代跳过比例等数字仅为作者文档声明，不是本项目实测；外部数据和检查点也未下载。
