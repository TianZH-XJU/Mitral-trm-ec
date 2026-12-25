# results

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

派生汇总指标、数据审计、错误类型学和诊断日志目录，实际跨 SCAN、COGS 及补充实验。

## 关键内容

- 数据清单包括 `scan_inventory.csv`（104 条件）和 `cogs_inventory.csv`（4 split）。
- 指标汇总包括 `stage3_screening_summary.csv`、`stage4_confirmation_summary.csv`、`cogs_multiseed_summary.csv`、`cogs_gen_summary.csv`、`cogs_adjacent_depth_transitions.csv`、`cogs_maxlen400_sensitivity.csv`。
- 审计及其他文件包括 `cogs_split_overlap_report.json`、`cogs_structural_length_audit.json`、`cogs_wrong_wrong_error_taxonomy.csv`、`repair_diag.log` 和 `figures/`。

## 后续工作约定

- 这些是生成物，不应手工修改数字或日志来对齐报告；修正应通过对应脚本在新输出位置重建，并保留旧版本、输入 dump 和哈希。
- `docs/EXPERIMENT_MAP.md` 只能追溯部分生产脚本，大型 taxonomy 及部分文件的明确生成语句未定位，不能推断命令。`cogs_wrong_wrong_error_taxonomy.csv` 约 29.75 MB、649,931 行，本轮只识别表头和用途。
- 历史报告存在撤回和修正，引用前须绑定实验代次。`cogs_structural_length_audit.json` 指出 `max_len=200` 对 `cp_recursion`、`pp_recursion` 存在长度截断混杂。
