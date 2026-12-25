# runs/gate_exp/p3r/p3r3

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

冻结 J4 的外层确认目录，`boot_n=20000`、`n_outer=645`。

## 关键内容

- 含两个 manifest、三份 confirm、`summary.json` 和四份各 645 行的 per-sample JSONL；完整 run 为 `1793872722`。
- s0 使用 GA 的 J4 且 `noninferior=true`；s1 使用 sepCMA、s2 使用 DE，均 `noninferior=false` 但 `point_feasible=true`；三种子的 J1 均为 `noninferior=true`。

## 后续工作约定

- `noninferior` 是 LCB 判定，`point_feasible` 是另一字段，二者不能互换；不能把 J4 概括为三种子全部通过。
- 早运行 `1793872588` 只留下 manifest 和 s0 per-sample，没有聚合 confirm，不得补造缺失汇总。
