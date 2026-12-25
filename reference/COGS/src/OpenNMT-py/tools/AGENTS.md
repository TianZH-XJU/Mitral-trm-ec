# reference/COGS/src/OpenNMT-py/tools

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

分词、BPE、词表、嵌入、模型工具及评估脚本目录，存在多重第三方许可边界。

## 关键内容

- 含 `apply_bpe.py`、`learn_bpe.py`、`create_vocabulary.py`、嵌入／模型工具、Perl 分词与 BLEU 脚本、`vid_feature_extractor.py` 及 `nonbreaking_prefixes/`。
- `tokenizer.perl` 和 `multi-bleu-detok.perl` 声明 LGPL 2.1 或更高版本；`detokenize.perl` 声明 Apache-2.0；BPE 文件注明来自 `rsennrich/subword-nmt`。

## 后续工作约定

- `tools/README.md` 仍留有“credit the authors and resolve license issues”的 TODO，不能把 OpenNMT 的 MIT 一概套用。再分发前必须逐文件核查许可和来源。
- 脚本会写入或链接输出文件，本轮未执行。
