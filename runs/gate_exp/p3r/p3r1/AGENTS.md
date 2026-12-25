# runs/gate_exp/p3r/p3r1

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

5 维 α 策略的进化搜索、控制组和消融目录。

## 关键内容

- 含 `feat_stats_s0/1/2.json`、多个 run manifest／controls／final／partial JSON，以及 `p3r1_1793894303_provenance.json`。
- `1793894303` 是纠正 mask 后的 B／C 重跑；此前还有完整或部分的 DE／GA／RS／sepCMA 记录，`best_em` 多为相对 alpha1 的 inner 结果。

## 后续工作约定

- provenance 明确记录纠正前工作树为 dirty，manifest 的 HEAD 仍含错误 mask；纠正后的执行源哈希对应后续提交 `56c7277`。引用消融前必须核对 mask 和源码版本。
- partial 不代表当前进程，inner 结果不得冒充 outer 确认；`mislabeled_ablation_archive/` 和 `truncated_archive/` 中的值不得用于纠正后的结论。
