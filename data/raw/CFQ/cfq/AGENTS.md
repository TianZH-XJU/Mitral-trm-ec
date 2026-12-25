# data/raw/CFQ/cfq

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

CFQ 包内目录，盘点时只包含划分数据目录，未见完整 `dataset.json`。

## 关键内容

- 直接子目录为 `scan-splits/` 和 `splits/`。
- `configs/cfq_manifest.json` 记录预期 `dataset.json` 为 4,655,893,185 字节，并说明因超过 GitHub 单文件限制而不入库、需另行下载。

## 后续工作约定

- 当前没有该大文件可供勘察，不能把现有 splits 当作完整 CFQ 原始数据集。
- 下载或补全前应核对官方来源、预期大小、SHA-256、许可及授权；大型文件内容未读取。
