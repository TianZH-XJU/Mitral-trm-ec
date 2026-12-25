# configs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

冻结数据身份、校验和划分的配置目录，是阶段 2/3 可复现实验的输入边界。

## 关键内容

- `scan_manifest.json`：104 个 SCAN 条件，记录 train/test 文件、SHA-256、行数、重叠审计、词表和长度统计。
- `cogs_manifest.json`：train 24,155、dev 3,000、test 3,000、gen 21,000；gen 为 21 类×1,000，并记录类别、SHA、词表及长度。
- `gate_split.json`：seed 0 的动词骨架分组，24,155 样本、6,792 组；base_train 16,904、gate_train 2,417、gate_validation 2,415、gate_confirm 2,419，并记录跨分区组泄漏为 0。
- `cfq_manifest.json`：CFQ 1.1 的下载 URL、大文件大小和 SHA-256 登记。

## 后续工作约定

- 配置由对应 build／freeze 脚本生成；修改后必须同步保留行数、分组、样本顺序和 SHA 审计，不得为对齐结果手工改动 manifest。
- 阶段 2/3 应读取这些清单固定文件与 split。manifest 是完整性线索，不等于本轮已重新下载数据或重算哈希。
- `cfq_manifest.json` 不证明 CFQ 大文件已经下载，也不证明已经建模；使用前检查实际文件和许可。
