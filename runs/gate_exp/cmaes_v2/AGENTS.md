# runs/gate_exp/cmaes_v2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

17 维 CMA-ES v2 搜索记录，适应度口径标注为 `group-K5-OOF, frozen N_cell_ref`。

## 关键内容

- `cmaes_v2_results.json` 含 40 代 `F`、theta 和验证结果；验证 `em_diff` 为 −0.04058／−0.02692／−0.04431。

## 后续工作约定

- 与 pilot 和 constrained 版本的参数、适应度口径不同，不应直接比较代际 `F`，也不能把 v2 视为已验证的推荐策略。
