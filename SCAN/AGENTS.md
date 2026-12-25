# SCAN

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

早期 SCAN 基线使用的第三方原始数据根；盘点时没有直接文件，也不构成完整官方镜像。

## 关键内容

- 仅见 `length_split/`，未见 `simple_split/`、`add_prim_split/`、`template_split/` 等其他划分。
- `src/data_scan.py` 还引用其他划分，并可在 `reference/SCAN-official` 回退查找。

## 后续工作约定

- 不能把当前 `SCAN/` 当作完整官方数据副本，也不能据 `results/scan_inventory.csv` 的 104 条件推断这些文件都在本目录。
- 第三方材料不自动适用仓库 Apache-2.0；上游 `reference/SCAN-official/LICENSE` 是面向 CommAI-env software 的 BSD 许可，数据再分发条款需另行核对。
