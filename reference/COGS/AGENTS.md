# reference/COGS

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

COGS 组合泛化语义解析数据集及使用 OpenNMT 的论文实验材料。

## 关键内容

- 含 `README.md`、`LICENSE`、`scripts/`、`src/OpenNMT-py/`；根 `LICENSE` 是 Copyright 2020 najoungkim 的 MIT。
- README 所述 `data/` 及 train、dev、test、gen、train_100、`gen_cases_to_paper_sections.json` 在当前目录列表中不可见。

## 后续工作约定

- 未核验实际数据或 case 映射。README 建议同时报告总体 generalization 和按 case 结果，并区分 lexical／structural，但不能据缺失文件补造映射。
- 数据和代码应分别确认再分发条件，不把根 MIT 自动扩展到所有内嵌第三方材料。
