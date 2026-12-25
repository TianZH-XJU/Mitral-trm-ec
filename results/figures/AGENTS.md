# results/figures

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

由实验结果派生的 PNG 图表目录，不是原始数据或模型权重。

## 关键内容

- 包括 `cogs_multiseed_dev.png`、`gate2_figA_accuracy_vs_depth.png`、`gate2_figB_transitions.png`、`stage3_figA_all_splits.png`、`stage3_figB_repairs_all_splits.png`，以及五张 `supp_fig*`。

## 后续工作约定

- 仅按文件名识别图表类型，未读取图像二进制或核验视觉内容。
- 生成链未完全确认：`e1_threshold_sweep.py` 主流程只写 JSON；`supp_figures.py` 的实际 `FIGS` 指向 `paper/legacy_v0/acl/figures`。不能擅自认定各 PNG 的生成或复制命令，应通过可复现绘图流程重建，不手工编辑图片。
