# runs/gate_exp/stage2/crossarch_latent

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

GRU／RNN／LSTM／T1 三种子、256 个 group-balanced 样本的 audited latent dynamics 汇总。

## 关键内容

- `crossarch_latent_summary.json`、`crossarch_latent_table.md`、`crossarch_latent_figure.png` 使用 20,000 次 group-cluster bootstrap；另含四架构三种子 `.pt` 和 `mamba_s0.json`。

## 后续工作约定

- Mamba 只做描述性分析，`n=64、d=64`，明确低于 e3≥0.30 gate，不与 256 样本四架构表直接比较。
- 特征尺度差异只能作为待验证假设；二进制 checkpoint 未读取，图片也未在本轮解码核验。
