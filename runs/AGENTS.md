# runs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

历史实验运行产物的根目录，保存旧 Phase 1、gate1／gate2 汇总，以及 COGS、SCAN stage3 和 gate_exp 等子实验。

## 关键内容

- 根文件包括 `phase1_training_s0.csv`、`phase1_fixedk_s0.csv`、`phase1_summary_s0.json`、`gate1_training_s0.csv`、`gate1_summary_s0.json`、`gate2_summary_s0.json` 及两份 gate2 轨迹 CSV。
- 子目录 `cogs/` 保存 COGS 评估与生成记录，`stage3/` 保存 SCAN 条件实验，`gate_exp/` 保存递归 GRU 与后续门控／跨架构实验。

## 后续工作约定

- 根汇总均只有 seed 0，不能作跨种子结论。phase1 的 fixed_k 未显式标注 split；gate2 汇总未给出逐 alpha 映射和 pass／fail 字段。
- gate2 multi 的部分信号 AUC 仅基于 `n_benefit=2、n_harm=2`，不应过度解读。旧 phase1／gate1 中 test 的使用方式也不代表当前确认性协议。
- 本目录是历史产物集合，不是统一推荐入口；引用任何数字前应绑定脚本、commit、checkpoint、数据 split 和最新审计。
