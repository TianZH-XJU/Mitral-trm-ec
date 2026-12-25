# runs/gate_exp/p3r/p3r1/mislabeled_ablation_archive

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

隔离保存两份错误 mask 的完整 ablation 记录。

## 关键内容

- 文件为 `p3r1_1793826685_s0_GA_ablB_WRONGMASK.json` 和对应 `ablC_WRONGMASK.json`；旧 B mask 为 `[0,1,0,0]`，旧 C 为 `[0,0,1,1]`，两者均记录 `best_em=0.869792`。

## 后续工作约定

- 纠正后重跑使用 B＝`[1,0,0,0]`、C＝`[0,1,1,0]`；归档数值不能作为纠正后 B／C 消融的证据，也不得删除以掩盖历史错误。
