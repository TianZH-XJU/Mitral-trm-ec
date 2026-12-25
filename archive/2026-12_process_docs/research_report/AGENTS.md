# docs/research_report

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

由 12 份 Markdown 组成的合并研究报告，覆盖研究问题、模型、协议、P2-R／P3-R 结果、负结果、局限、复现材料和偏差披露。

## 关键内容

- 主体为 `01_research_question.md` 至 `10_final_findings.md`，另含 `deviations_and_disclosures.md`、`reproducibility.md` 和 `figures/`。

## 后续工作约定

- 文档主结论是简单阈值停算较稳健，而 EC 联合策略在 s1／s2 确认失败；但 fold-4 曾被 P2-R-1 使用，不能称完全未触碰数据。
- 文中“76／76 PASS”只是文档声称，本轮未运行审计。`06_p3r_evolutionary_search.md` 与 `08_negative_results_and_limitations.md` 的消融表述不一致，引用前须交叉核对。
- `deviations_and_disclosures.md` 的 P4 记录了 mask 错位及补跑；不得混用旧的 `A=B=C=D` 与修正后的结果。
