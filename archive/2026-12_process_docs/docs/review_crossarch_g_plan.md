# Cycle G 计划 — 补齐实验证据（用户 2026-12-24 指示：先方案后跑）

用户三项决定：① 先出详细代码方案与算力预算，确认后再跑；② Transformer 官方 gen 只跑 Halt+e1+e3 三策略；③ 随机停算基线保持 3 次重复。目标对应清单 E1/E2/E3（补齐）/E4/E5（呈现层）；E6 维持可选不做。全程沿用 0–7 纪律与既有约束：冻结阈值 τ0=0.85/τ1=0.90 不重调、图不动、结果文件只新增不覆盖。

## G0 代码审计结论（已完成，只读）

1. **解码器抽象已就绪**：`tracer/halting.py` 定义 `TensorOps` 协议（encode / base_step / refine / logits）+ `CausalHaltingDecoder` + `CallAudit` 前向钩子审计（base==n_generated、refine==n_cell−n_generated 两条恒等式）。只实现了 `GRUOps`。
2. **RNN/LSTM 模型与权重**：`scripts/stage2_rnn_lstm.py` 的 `RecursiveRNN`（nn.RNNCell，单状态 h）/`RecursiveLSTM`（nn.LSTMCell，双状态 (h,c)），与 GRU 同框架（同 vocab、R2 多深度监督、K=3、共享输出头、EMB=64/HID=128）。权重：`runs/gate_exp/stage2/{rnn,lstm}_s{0,1,2}.pt`（`crossarch_latent/` 下另有副本）。
3. **Transformer**：`scripts/e6_transformer_pilot.py` 的 `RecursiveTransformer` + `decode_incremental`（逐样本解码，支持 force∈{0,1,3} 与双门控 halting）；权重候选 `runs/gate_exp/stage2/T1_s{0,1,2}.pt`（与 `supp/`、`crossarch_latent/t1_*` 哈希不同——**需在 smoke 里用 256 子集 forced-e3 EM 指纹锁定论文权重**：`e9_stats_sensitivity.json` 存有 12 行 reference_em_pct 可逐一比对）。
4. **KL 信号已在框架内**：`tracer/halting.py` 的 `sig["kl"]` 即相邻迭代分布 KL，且文档明确 update-dependent 信号需先执行第 k 步才能评估——E4 的"KL 退出必须先付 e1 计算代价"审计语义框架已在，只差策略包装。
5. **E8 脚本为模板**：`scripts/e8_test_gen_baselines.py`（311 行）：校准（训练样本上匹配停机率）、10 策略、配对 bootstrap、McNemar、逐样本 JSONL、unseal 记录。vocab 统一为 `runs/gate_exp/vocab.json`。
6. **既有等价性测试可复用**：`scripts/test_train_inference_equiv.py`（训练前向 vs 推理解码等价）与 E8 smoke 的"singleton vs batched 逐行一致"检查，作为新 Ops 的正确性门。

## G1 代码改动清单（一次写齐）

| 文件 | 改动 |
|---|---|
| `tracer/halting.py` | 新增 `RNNOps`、`LSTMOps`（LSTM 的 z=(h,c) 复合态，logits 取 h）；新增 `KLExitPolicy`（相邻迭代 KL<δ 退出；δ 两档：5e-4 与训练集对齐档） |
| `scripts/e10_crossarch_official.py`（新） | 复刻 E8 结构 + `--arch {gru,rnn,lstm,tfm}`；策略矩阵见下；逐架构 loader 与 checkpoint 表；TFM 走逐样本解码器（EM/N_cell 逐样本计量与批量执行器同义，wall-clock 不混算，表注单列协议） |
| `scripts/e10_*.py` 附属 | forced e2（base+2 refine）加入深度档 {0,1,2,3}；随机基线沿用 3 次重复；entropy/margin/gate0/KL 的匹配阈值全部只在训练校准样本上选 |
| `tests/test_e10_crossarch.py`（新） | Ops 单元测试（LSTM 双态 refine 往返）、KL 计费恒等式（KL 策略的 n_cell ≥ 同 token 深度的 forced-e1）、singleton-vs-batched 等价、CallAudit 恒等式 |
| checkpoint 指纹检查 | smoke 阶段以 256 子集 forced-e3 EM 对 `e9_stats_sensitivity.json` 的 12 行逐一比对（误差 ≤1 例），锁定各架构论文权重并记录哈希 |

**策略矩阵**（× 每 arch×seed×split；"✓"=跑）：
| 策略 | GRU test/gen | RNN test/gen | LSTM test/gen | TFM test/gen |
|---|---|---|---|---|
| forced e0/e1/e3 | 已有 | ✓/✓ | ✓/✓ | ✓/✓ |
| forced e2 | ✓（补，可选） | ✓/✓ | ✓/✓ | ✓/— |
| halting（冻结 0.85/0.90 迁移） | 已有 | ✓/✓ | ✓/✓ | ✓/✓（三策略之一） |
| gate0_only / entropy / margin / random×3 | 已有 | ✓/—（gen 不跑，省 ~3–5h） | ✓/— | —/— |
| KL-exit δ=5e-4 + matched | ✓/✓ | ✓/— | ✓/— | ✓/— |

（gen 上非核心基线的取舍在 G4 前按实际速度复核，原则：先把 e1/e3/Halt 全架构落地。）

## 算力预算（2 线程 CPU，实测锚点：GRU test 97–105s/seed、gen 1,327–1,410s/seed，E8 实测）

| 阶段 | 内容 | 预估 |
|---|---|---|
| G2 smoke | 指纹锁定 + 每组合 200 条 + 等价/审计测试 | 1–2 h |
| G4-i | RNN+LSTM test（9+9 权重 × 7–10 策略） | 0.5–1.5 h（两进程并行 ~0.3–0.8h） |
| G4-ii | RNN+LSTM gen（9+9 权重 × 5–6 策略） | 6–12 h（并行减半至 3–6h） |
| G4-iii | TFM test（3 权重 × 5 策略，逐样本） | 0.5–3 h（smoke 实测定） |
| G4-iv | TFM gen（3 权重 × 3 策略，逐样本） | 2–12 h（smoke 实测定；超 12h 则停下向您汇报再定） |
| G4-v | GRU 补 e2 + KL-exit 两档（test+gen） | 2–4 h |
| G5 | E5 呈现层重算（纯日志，无推理） | <0.5 h |

单进程串行总计 ≈ 12–24 h；RNN/LSTM/GRU 三进程并行可压到 ≈ 6–12 h 挂钟。断点续跑：逐 (arch,seed,split) 落盘，重启只补缺。

## G2–G7 流程（沿用既有纪律）

- **G2 smoke**：200 条/组合；指纹锁定权重；singleton-vs-batched 逐行一致；CallAudit 恒等式全过；峰值 RSS 门（沿用 ~500 MiB 上限）；smoke 输出独立文件，不触碰官方集阈值（记录进 unseal 注记，延用 E8 的口径）。
- **G3 双代码审核子代理**（fact：策略/校准/计费语义与 E8 一致；technical：Ops 正确性、TFM 协议隔离、断点与资源安全）。发现错误回 G1。
- **G4 全量运行**：分 i–v 阶段按预算顺序跑；RSS+进度监视子代理（延用 B4 监视模式，卡死 30 分钟自动报告）；TFM gen 前 smoke 实测 ms/样本后再放行。
- **G5 结果分析子代理**：EM/CI/调用比/分歧对全表核验；E5 呈现层：零分歧行单侧 95% 上界三档（1.1634%/0.0998%/0.0143%）、新行并入五档 NI 网格（−1/−0.5/−0.25/−0.1/0）、KL-exit 的 N_cell 对比（同一 token 上 KL 判定必须 ≥ forced-e1 计费）。
- **G6 主题偏离审核子代理**；**G7 下一步计划**（→ Cycle H）。

## 验收标准

1. 四架构 × 3 种子在官方 test（3,000）全部有 forced e0/e1/e2/e3 + halting 的 EM、Δe3/Δe1（含 95% CI）、调用比、分歧对计数、hook 审计通过。
2. gen（21,000）：GRU 已有；RNN/LSTM 全策略按矩阵；TFM 三策略。
3. KL-exit 两档在 test（四架构）与 gen（GRU）有完整行，且 N_cell 计费对比成立（数字直接支撑对 Geiping 的区分句升级）。
4. 全部新结论都有逐样本 JSONL + 汇总 JSON + 独立审计文件，不覆盖任何既有输出。
5. E5 呈现层三件套（Table B 数据、one-sided 上界、Δe1 CI）就绪，供 Cycle H 塞表。

## Cycle H 预告（论文整合，G7 后单独走 0–7）

你第三部分 14 项微调全部执行（含 Table 4/5 引用顺序、Table 9 空格填 `?`+caption n=256、§5.3 six→four、dev 句写明 e3、abstract 括号说明、§2 KL 计费区分句指向新表）；新增 Table 4b/Table A/Table B 三张 `\scriptsize` 紧凑表；按你第四部分压缩菜单腾版面（§5.2/§2/§1/§3/§4/§5.4+§6 合计约 36–48 行）；编译维持 8 页正文整、0 错误；候选目录编译→双评审→快照应用→PDF 字节提升→分析/主题审核→提交。

## 风险与对策

- **权重来源歧义**（TFM 三套候选）：smoke EM 指纹锁定，锁定记录写入审计 JSON。
- **TFM 逐样本速度**：smoke 实测后再放行 gen；超预算自动停下汇报。
- **LSTM 双态适配**：单元测试 + singleton 等价门 + 审计恒等式三重防护。
- **零宽 CI 复现**（n=3000/21000 分歧对极少）：McNemar 用精确检验并落盘 b/c 计数（E8 同款）。
