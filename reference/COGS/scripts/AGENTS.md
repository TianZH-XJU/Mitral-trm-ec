# reference/COGS/scripts

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

把 COGS TSV 转换为 OpenNMT 输入，并执行预处理、训练和推理的脚本目录。

## 关键内容

- 含 `reformat_data_for_opennmt.py`、`opennmt_preprocess.sh`、`run_lstm_uni.sh`、`run_lstm_bi.sh` 及三份 `run_transformer*.sh`。

## 后续工作约定

- 转换脚本会创建目录和 source／target／vocabulary 文件；运行脚本会生成 `.pt`、检查点、日志和预测，并使用 GPU，本轮均未执行。
- README 与脚本存在路径称呼差异，后续应以实际脚本参数和目录为准；执行前须确认输出位置和授权。
