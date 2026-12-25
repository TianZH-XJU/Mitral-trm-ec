# runs/gate_exp/p2r/p2r1

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

冻结深度 3／3／1、`budget=336`、`em_margin=0.005` 的 P2-R-1 外层评估。

## 关键内容

- 控制策略为 `thr(0.85,0.90)`；目录含多个 run manifest、各算法 JSON／CI、thr JSON 和每种子四份 outer JSONL，完整 outer JSONL 均为 645 行。
- 完整 run `1793775072` 中三种子的 thr ratio 约 0.257462／0.256988／0.521153；部分 sepCMA 等候选存在 `outer_feasible=false`。

## 后续工作约定

- `1793774526`、`1793774950` 只有 manifest；部分 s0 DE／GA 的 CI 标注 `search="kept_from_242bf96"` 且 `train_best_em=null`。
- reused search、完整搜索和仅 manifest 运行必须分开引用，并保留 run_id、commit 和逐种子可行性，不能概括为“所有算法可行”。
