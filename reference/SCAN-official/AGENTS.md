# reference/SCAN-official

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

SCAN 语言驱动导航命令、动作序列及组合泛化 train／test 拆分的官方参考数据目录。

## 关键内容

- 含 `README.md`、`LICENSE`、`tasks.txt`，以及 `add_prim_split/`、`few_shot_split/`、`filler_split/`、`length_split/`、`simple_split/`、`template_split/`。
- README 引用 Lake & Baroni（ICML 2018），称 `tasks.txt` 包含超过 20,000 条命令；共有 209 个 `.txt` 数据文件。

## 后续工作约定

- 许可证文本明确写“BSD License / For CommAI-env software”，不是根项目许可证的继承；数据再分发条款应另行核对。
- 本轮未逐文件全文阅读或转储数据。此目录没有训练代码或本地指标报告，不能把数据文件当作模型产物。
