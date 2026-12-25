# reference/COGS/src/OpenNMT-py/onmt/tests

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

OpenNMT 单元测试、测试辅助脚本和文本 fixtures 目录。

## 关键内容

- 覆盖 attention、beam search、copy generator、embeddings、audio／image／text dataset、models、preprocess、translation server 等；另含测试 Shell 脚本、`output_hyp.txt`、`sample_glove.txt`。

## 后续工作约定

- 测试脚本会下载数据／模型、训练、删除临时文件并写日志，本轮未运行。`output_hyp.txt` 和 `sample_glove.txt` 是测试输出／嵌入 fixtures，不是本项目实验指标报告。
