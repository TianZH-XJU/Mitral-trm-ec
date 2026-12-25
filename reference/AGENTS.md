# reference

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

独立第三方参考代码、数据和实验材料的汇总目录，不属于根项目的统一源码包。

## 关键内容

- 根目录没有直接文件；直接子目录为 `COGS/`、`SCAN-official/`、`TaH/`、`TinyRecursiveModels/`、`pycma/`。
- 许可边界各不相同：COGS 与内嵌 OpenNMT-py 为 MIT，但 OpenNMT `tools/` 另含 LGPL、Apache 及待确认材料；SCAN-official 是面向 CommAI-env software 的 BSD；TaH 为 Apache-2.0，内嵌 minisgl 为 MIT，NCCL 头文件保留 NVIDIA 许可；TinyRecursiveModels 为 MIT；pycma 为 BSD 3-Clause。

## 后续工作约定

- 不要把仓库根项目的许可证、命令或编码约定自动套用于这些独立子树；修改、再分发前必须逐目录检查上游 LICENSE、README 和来源声明。
- 除用户明确要求的目录说明外，应将这些快照视为只读参考，适配放在项目外层；不要运行其中下载、训练、服务或构建脚本而产生副作用。
