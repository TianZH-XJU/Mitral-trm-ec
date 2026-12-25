# runs/gate_exp/traj

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

R1／R2 三种子的 gate 聚合轨迹数据目录。

## 关键内容

- 共 18 个 JSONL，split 为 train／validation／confirm；记录 `idx`、`group_key:null`、各深度 `em／n_gen／eos`，以及 top1、margin、entropy、dz 等 `sig`。
- 抽样确认 train＝2,417、validation＝2,415、confirm＝2,419 行；每份约 1.2 MB。

## 后续工作约定

- 只抽读代表性首条记录，未全量转储；`group_key` 为 null，且 schema 和数值不同于 `traj_v2`，两类文件不能直接混用。
