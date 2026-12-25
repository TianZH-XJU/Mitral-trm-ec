# runs/gate_exp/stage2/latent

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

R1／R2 的 token 级 latent 轨迹及深度统计、转换关联和 AUC 分析。

## 关键内容

- 含 `latent_analysis.json`、`latent_summary.png`，以及 `latent_traj_R1_s0/1/2.pt`、`latent_traj_R2_s0/1/2.pt`。

## 后续工作约定

- 分析 JSON 约 72 KB、3,252 行，本轮只读取结构和关键指标段，未逐行读全；没有单一总判决。
- .pt 轨迹未转储或反序列化，引用前应回源核对模型、种子、token 范围和指标定义。
