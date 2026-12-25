# data/raw/CFQ

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

CFQ 原始数据区，盘点时仅含 `cfq/` 子目录，没有直接文件。

## 关键内容

- 外部 `configs/cfq_manifest.json` 记录 CFQ 1.1、官方下载 URL、预期 `dataset.json` 大小和 SHA-256，并声称 splits 已入库。

## 后续工作约定

- manifest 中的入库和完整性声明未通过 Git 或重新哈希验证。子树内未见 CFQ LICENSE 或隐私说明，许可、隐私条款均标为未确认。
- 不能将根仓库许可证直接套用于 CFQ，也不能把 manifest 当作大文件已下载的证据。
