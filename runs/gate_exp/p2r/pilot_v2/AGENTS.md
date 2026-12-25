# runs/gate_exp/p2r/pilot_v2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

model／opt seed 均为 0、group-balanced 256 子集的 P2-R pilot 系列。

## 关键内容

- 使用 `budget=336`、`em_margin=0.005`；目录含五个 manifest，以及 DE／GA／sepCMA 的 final／partial 文件。
- run `1793749853` 的最终外层记录为 n＝645，三种算法均可行；早三个 GA partial 分别记录 evals 160／32／320。

## 后续工作约定

- partial 中的 `status="running"` 只是历史快照字段，不代表当前仍有进程；`1793729629` 和 `1793738522` 仅有 manifest。
- 各 manifest 的 commit 不同，文件未说明每次迭代原因，不能擅自补写或把 partial 当最终结果。
