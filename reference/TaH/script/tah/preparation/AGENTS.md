# reference/TaH/script/tah/preparation

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH 训练数据及基模型准备脚本目录。

## 关键内容

- `download.py`、`filter_split.py`、`label.py`、`prune.py` 分别负责下载 OpenR1、按 99%／1%（seed 42）划分 train／eval、生成 per-token `mismatch` 标签、按校准损失剪层。

## 后续工作约定

- `download.py` 顶层就会触发下载，其他脚本也会写数据集或模型，均未执行。文档和配置同时出现 `openr1-math` 与 `openr1_math` 拼写，使用前须核实实际路径，不能假定示例可直接运行。
