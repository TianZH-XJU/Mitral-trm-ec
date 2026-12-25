# reference/TaH/script/tah2/recipes/qwen3_4b

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

Qwen3-4B 的标准与 TaH2 配方目录。

## 关键内容

- 含 `sft_base.yaml`、`sft_tah.yaml`；TaH 隐藏尺寸为 2560，`max_iter` 分别为 1／2。

## 后续工作约定

- 数据指向外部 `data/4b/{train,eval}`，默认 `dp: 8`；没有本地数据或检查点，本轮未执行。
