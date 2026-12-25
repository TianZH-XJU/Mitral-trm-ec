# SCAN/length_split

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

SCAN length split 的原始文本数据目录，不是模型生成的派生数据。

## 关键内容

- `tasks_train_length.txt` 和 `tasks_test_length.txt` 均采用 `IN: … OUT: …` 格式。
- `configs/scan_manifest.json` 记录训练文件 16,990 行、测试文件 3,920 行及对应 SHA-256。

## 后续工作约定

- 本轮未重新计算哈希；原始文件应保持只读，修正须形成新版本并同步更新清单。
- `NOTES.md` 和 `REPORT_phase1.md` 记录该划分已有历史训练、开发及测试评估，不能再当作完全未使用的 holdout。
