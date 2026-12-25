# runs/gate_exp/stage2/superseded

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

明确归档的旧 RNN／LSTM／Mamba checkpoint、latent、eval 和日志。

## 关键内容

- 文件包括 `lstm_*`、`rnn_*`、`mamba1_*` 的旧 `.pt`、JSON 和 log，以及 `mamba1_s0_64subset_optimistic.log`。

## 后续工作约定

- 旧 RNN／LSTM 多组 EM 接近零；Mamba 日志含发散损失和 `FloatingPointError: non-finite loss`，LSTM 另有 `da_cos_h` 转换导致的 `ValueError`。
- 不得作为当前入口或与根目录 v2 结果直接比较；必须按 subset 和 checkpoint 来源核验，不能只看“stable”或“optimistic”文件名。
