# runs/gate_exp/p2r

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

因果执行一致性、缓存／性能基准、阈值前沿和随机 genotype 前沿目录。

## 关键内容

- 关键文件为 `p2r0a_consistency.json`、`p2r0b_benchmark.json`、`p2r0c_frontier.json`、`p2r_causal_frontier.json` 及三份各 2,304 行的 per-sample JSONL。
- 子目录 `p2r1/` 进行外层算法评估，`pilot_v2/` 保存 pilot 系列。

## 后续工作约定

- 既有记录中 `p2r0a` 的 `overall_pass=true`、`p2r0b` 的 `cache_consistency=true` 均未在本轮重跑。
- benchmark 的两次重复差异较大且机器信息不完整；causal frontier 是 EM／`N_cell` 分布，没有单一总判决，不能混作墙钟或统一有效性证明。
