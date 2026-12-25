# runs/gate_exp/traj_v2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

与 `traj/` 同名的 R1／R2、三种子、三 split 轨迹的 v2 版本。

## 关键内容

- 共 18 个 JSONL，记录改用 `category` 而非 `group_key:null`，`n_gen` 和 `sig` 数值也不同；抽样行数同样为 2,417／2,415／2,419。

## 后续工作约定

- 子树内未确认 v2 相对旧版的具体代码改动，不能擅自解释差异，也不能与 `traj/` 按同名文件直接合并。
- `p2r0a_consistency.json` 只引用其中的 R2 train／validation 资产，不能扩展成对全部 18 份文件的验证。
