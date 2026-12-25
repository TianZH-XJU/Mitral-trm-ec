# reference/COGS/src/OpenNMT-py/docs/source/options

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

命令行选项文档目录。

## 关键内容

- 含 `preprocess.rst`、`server.rst`、`train.rst`、`translate.rst`。

## 后续工作约定

- 内容通过 Sphinx argparse 指令引用实际 parser；整理文档应与 `onmt/bin/` 和 `onmt/opts.py` 保持对应，而不是另行发明参数。
