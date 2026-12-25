# runs/gate_exp/stage2

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

跨架构训练、评估、GRU α 搜索、确认实验、运行时审计和 latent 分析的主目录。

## 关键内容

- 含各架构 eval JSON／log、45 个 GRU 搜索 JSON、`optimizer_summary.*`、`alpha_confirm.*`、`transfer_summary.*`、`runtime_*`、`t1_*`，以及 T1／RNN／LSTM／Mamba 和 latent `.pt`。
- 子目录 `crossarch_latent/` 保存跨架构轨迹汇总，`latent/` 保存 R1／R2 轨迹，`superseded/` 隔离旧版本。

## 后续工作约定

- 多版本共存，不能默认最新文件名就是推荐入口。`gru_s1_v3.log` 有 `MAX_LEN` 未定义错误，v4 才有完整搜索记录；`.err` 为空也不能证明搜索成功。
- `alpha_confirm` 中 s0／s1 为 `non_inferior=false`、s2 为 true；冻结 GRU s0 GA 的零样本迁移仅 4／9 通过预注册判定，其余为 `INCONCLUSIVE`。
- Mamba 不同日志的 e3 结果和 subset／checkpoint 映射不一致，不能混用。不同 batch、样本数和 executor 的绝对耗时不可直接比较；优化效应还需考虑报告中有限的 statistical power。
