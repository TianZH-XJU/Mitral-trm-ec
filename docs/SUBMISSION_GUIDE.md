# NAACL 2027 SRW 提交指南（TRACER）

> 本文是 TianZihan 的操作单。按顺序做即可；带 ⚠️ 的地方需要人工判断。

## 0. 提交的是什么

- **稿件**：`paper/acl/main.pdf`（12 页构建版，SHA-256 前 16 位 `6f7dc251c5b95e5a`）。
  - GitHub 页面：`https://github.com/TianZH-XJU/Mitral-trm-ec/blob/main/paper/acl/main.pdf`
  - 直接下载：`https://github.com/TianZH-XJU/Mitral-trm-ec/raw/main/paper/acl/main.pdf`
  - 下载后可用 `sha256sum main.pdf` 核对前缀一致，确认没有拿错旧版。
- **匿名镜像**：`https://anonymous.4open.science/r/NAACL-SRW/`（论文附录 A 已引用）。
  ⚠️ 提交前到 anonymous.4open.science 后台刷新一次，确保镜像内容 = GitHub `3f84d7b` 或更新。

## 1. OpenReview 表单逐字段

| 字段 | 填写内容 |
| --- | --- |
| Title | `TRACER: Token-level Recursive Analysis, Control, and Evolutionary Refinement for Sequence Models` |
| Authors | TianZihan、Yang Li（已加，确认机构后保存） |
| Keywords | `adaptive computation, efficient inference, recursive sequence models, confidence-gated halting, non-inferiority testing, compositional generalization, latent dynamics, evolutionary search` |
| TL;DR | `A measurement-first framework shows when a confidence gate can safely skip the remaining refinement steps of recursive sequence models, and when it cannot.` |
| Abstract | 下方"摘要粘贴块"原文粘贴（与 PDF 摘要逐字一致，公式保持 `$e_3$` 形式） |
| PDF | 上传第 0 步的 main.pdf |
| Proof of Student Status | 第一作者的学生证/在读证明 PDF |
| Paper Length | **Long Paper**（正文含结论 8 页 = long 上限；Short 上限 4 页装不下） |
| Submission Category | **Research Paper** |
| Publication Type | **Archival**（已确认：进 NAACL 2027 SRW 论文集） |
| Concurrent Submissions | **No**（已确认：首次投稿，未投任何其他 venue，含 ARR） |
| Related Submissions | **None**（已确认：无前次版本、预印本或研讨会报告） |
| Reviewing Service Acknowledgment | ✅ 勾选（志愿服务仅适用于"3+ 篇同行评审论文的资深博士生/博后/教师"；学生作者不触发，无需填 Google 表） |
| Email Sharing | ✅ 勾选 |
| Data Release | ✅ 勾选 |
| License | **CC BY 4.0**（*ACL 标准论文许可；代码库的 Apache 2.0 是独立一层，互不冲突） |
| Readers | 默认（NAACL 2027 SRW + Program Chairs） |
| Signatures | 随作者列表自动带出，确认两位都在 |

## 2. 摘要粘贴块

```text
Recursive sequence models reapply a shared refinement operator to improve a prediction, yet standard deployments execute a fixed number of steps for every token, spending compute on tokens that have already settled. We present TRACER, a framework that measures token-level transitions, halts refinement on causal confidence, audits executed calls, and tests a step-size policy for latent updates. On COGS with frozen checkpoints, threshold halting is non-inferior on 9 of 12 architecture-seeds of a 256-example training subset (the six zero-discordant cases bound the discordant rate at 1.16%, one-sided 95%) while executing 26-32% of the forced-$e_3$ call count, and forward hooks confirm that skipped refinements never run. On the official test and generalization splits the rule stays non-inferior to forced $e_3$ for every GRU and LSTM seed and five of six Vanilla RNN seed-split pairs at 26-36% of the forced-$e_3$ call count, and matches forced $e_1$ on the GRU test split with about half of its calls. On the Transformer the depth curves decide: the seed whose accuracy has settled after $e_1$ is statistically indistinguishable from forced $e_3$ on test and significantly better than it on generalization, while the two seeds whose accuracy still climbs after $e_1$ lose $0.7$-$2.6$pp on both splits. Latent traces partition the architectures' latent states into two regimes: bounded gated states saturate after the first refinement, whereas unbounded accumulators continue changing across depths. As a secondary probe, a derivative-free search over latent step sizes improves the 192-example inner-subset exact match by as much as four examples in a single search run and passes held-out confirmation on one of three seeds. We release the framework and its audit protocol.
```

粘贴后点 Preview 检查：`$e_3$`、`$e_1$`、`$0.7$-$2.6$pp` 应渲染为公式。

## 3. 提交前 60 秒自检

1. PDF 首页 = "Anonymous ACL submission"，无作者名（已验证）。
2. PDF 元数据无姓名（Title/Author 字段为空，已验证）。
3. 第 11 页附录有 anonymous.4open.science 链接（已验证）。
4. 上传后下载回 OpenReview 生成的副本，与本地 SHA 比对（OpenReview 可能重写元数据，内容一致即可）。
5. ⚠️ 摘要与 PDF 摘要逐字一致（审稿人会对照）。

## 4. 提交后

- 保存确认邮件与 OpenReview 编号。
- 若匿名镜像后续更新代码，重新提交revision 或在 rebuttal 中说明即可，不必撤稿。
