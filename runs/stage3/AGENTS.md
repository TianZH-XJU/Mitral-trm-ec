# runs/stage3

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

SCAN 多条件阶段实验产物，比较 E0／R1／R2 的 dev／test、额外调用、自由运行预测和逐 token 轨迹。

## 关键内容

- 盘点时共 73 个文件：36 个 `result_*.json` 覆盖 8 个 condition，`scan_final_test_results.json` 含 18 个模型／条件条目，另含 12 个 `freerun_*.jsonl` 和 24 个 `traj_*.csv`。
- `addprim_jump` 和 `template_opposite_right` 有 E0／R1／R2 的三种子；其余 6 个 condition 各只有 seed 0。轨迹 CSV 合计约 249.4 MB。

## 后续工作约定

- 36 个独立 result 文件的 `test` 全部为 `null`，只有 dev 结果；final test 汇总仅覆盖 `addprim_jump` 和 `template_opposite_right`，不能外推到其余条件。
- dev 与 test 不能混读，例如 `addprim_jump R1_s0` 的 dev extra＝3 为 0.939394，而 final test 同配置仅 0.004801。
- result 文件引用 `runs/stage3/*.pt`，但当前目录没有 `.pt`，不足以独立复现模型评估。应区分 result／dev、final test、freerun 和 traj 四类 artifact，并回查 condition 的正式构造方式。
