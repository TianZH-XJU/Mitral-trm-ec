# runs/gate_exp

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

递归 GRU 基础模型及 gate、因果停算、step-size、跨架构实验的历史产物根目录。

## 关键内容

- 根文件含 `R1_s0.pt`–`R1_s2.pt`、`R2_s0.pt`–`R2_s2.pt`、`vocab.json`、`base_manifest.json` 和 `p2r_unit_tests.json`。
- `base_manifest.json` 记录 seeds 0／1／2、15 epochs、emb 64、hid 128、batch 32、lr 0.001、max_extra 3、n_train 16,904 及 checkpoint／vocab／data／split 哈希；单元检查记录七项均为 true。

## 后续工作约定

- 所有内容按历史产物处理，不是当前统一推荐入口。.pt 未反序列化，单元检查也未在本轮重跑。
- 引用结果必须按子目录的 run_id、commit、checkpoint、数据 split 和 inner／outer 口径定位，不能在根层跨实验汇总。
