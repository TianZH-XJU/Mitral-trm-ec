# runs/gate_exp/p3

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

RuleGA 与 MLP-GA 表示形式的历史比较。

## 关键内容

- `p3_results.json` 使用 `budget=336`、`lambda_c=0.02`，另记录 8 条规则、默认深度及 51／61／89 个 active connections。

## 后续工作约定

- RuleGA 与 MLP-GA 的外层 ratio 和 EM 差随种子变化，文件没有统一 CI 或非劣效总判决，不能据此宣称某种表示全面更优。
