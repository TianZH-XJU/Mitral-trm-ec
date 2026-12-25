# reference/SCAN-official/add_prim_split

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

添加新 primitive 的泛化拆分目录。

## 关键内容

- 含 `tasks_{train,test}_addprim_jump.txt`、`tasks_{train,test}_addprim_turn_left.txt` 和 `with_additional_examples/`。

## 后续工作约定

- README 说明 jump 训练集包含不含 jump 的组合任务及过采样的孤立 jump，测试集包含组合 jump；turn left 为类似设置。文件是文本数据集，不是模型检查点。
