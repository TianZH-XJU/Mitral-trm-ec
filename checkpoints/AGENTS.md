# checkpoints

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

发布用的冻结递归 GRU 权重及配套词表目录，不等同于 `runs/` 中的全部实验权重。

## 关键内容

- `R2_s0.pt`、`R2_s1.pt`、`R2_s2.pt` 按 README 是 seeds 0／1／2 的 `RecursiveSeq2Seq.state_dict`，标称约 560K 参数、embedding 64、hidden 128、最多三次 refinement。
- `vocab.json` 含 `src_itos`、`tgt_itos`；盘点时解析得到源词表 725 项、目标词表 681 项，前四项为 `<pad>`、`<bos>`、`<eos>`、`<unk>`。
- `README.md` 说明架构、特殊 ID 和加载方式。

## 后续工作约定

- 三份 PT 是发布权重，本轮未读取二进制或实际加载；目录没有独立校验清单，完整性需对照外部 manifest／发布记录。
- 权重与词表应作为配套冻结版本，不手工编辑、替换或覆盖；其他架构及逐次运行权重不在此目录。根 `.gitignore` 明确要求 checkpoint 继续入 Git，不能统一忽略所有 `.pt`。
