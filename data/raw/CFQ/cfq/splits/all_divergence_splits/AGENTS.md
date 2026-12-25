# data/raw/CFQ/cfq/splits/all_divergence_splits

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

上游 CFQ divergence 生成划分及说明目录，属于原始 split 工件，不是本仓库模型实验的派生指标。

## 关键内容

- 盘点时共 364 项：360 个 `divergence_split_*.json`、3 个 `mcd*.json` 和 1 个无扩展名 `README`。
- README 说明文件名中的 `d` 是目标 divergence、`s` 是训练数据比例、`r` 是随机种子，并给出 MCD1–3 到具体 divergence 文件的映射。

## 后续工作约定

- `configs/cfq_manifest.json` 所称“364 divergence”未说明是否包含 MCD 或 README，不能直接等同这里的文件名前缀计数，需核对统计口径。
- 大型 JSON 未读取；划分映射、重复文件和哈希应在使用前核验，不手工编辑生成物。
