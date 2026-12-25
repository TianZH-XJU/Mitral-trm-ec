# runs/gate_exp/supp

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

补充实验 E1–E9、T1 checkpoint 和出版物检查产物目录。

## 关键内容

- E1／E2 保存阈值与 readout 扫描；E3 保存 batching 墙钟；E4 保存 COGS dev 确认；E5／E5b 保存 step-size 诊断；E6 保存 Transformer pilot；E7 保存 beam 比较。
- E8 及六份 per-sample 保存官方 test／gen 基线，E9 保存非劣效边界敏感性；另含 T1 `.pt`、`visual_layout_report.json` 和四个出版检查子目录。

## 后续工作约定

- E8 已接触官方 test／gen，不能再称其为未使用 holdout；E9 显示更严格边界会改变结论，例如 0pp 下 gen 的 non-inferior／worse／inconclusive 为 4／1／1，不能只报告主边界。
- E7 beam 的 `search_ncell` 明显高于 winner `N_cell`，不能只报告 winner 成本；E6 Transformer 属于 pilot，不是最终确认。
- 大型 E1／E2／E8／E9 文件只抽读关键段。`visual_layout_report.json` 记录 orphan headings、`out_of_box=1`、`overlaps=3`、`tiny=908`，不能因另一个 checker 返回空对象而忽略。
