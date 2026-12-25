# reference/SCAN-official/few_shot_split

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

SCAN few-shot 拆分目录。

## 关键内容

- 共 110 个文件，覆盖 `N=1,2,4,8,16,32,64,128,256,512,1024`、5 个重复及 train／test。

## 后续工作约定

- README 说明从 0-filler 条件开始，向训练集加入 N 个 1-filler 示例；不要把文件名中的 N 解释为模型参数或迭代次数。
