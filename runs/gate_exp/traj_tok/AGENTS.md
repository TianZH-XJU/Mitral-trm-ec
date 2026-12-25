# runs/gate_exp/traj_tok

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

仅 R2 三种子的 train／validation token 级轨迹目录。

## 关键内容

- 共 6 个 JSONL，记录 `em0/1/3`、`n0/1/3`、`eos0/1/3`，以及逐 token 的 `top1／margin／ent` 数组和 `h0／h1／h3`。
- 抽样文件约 7.6 MB，行数为 2,417／2,415。

## 后续工作约定

- 没有 confirm 文件；大型 token 数组只读取首条 schema，未转储。它比 `traj/` 更细粒度，不能直接替代聚合轨迹或假设已完成 confirm 评估。
