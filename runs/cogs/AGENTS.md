# runs/cogs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

COGS 模型评估、检查点、生成结果和轨迹目录。

## 关键内容

- `result_{E0,E0W,R1,R2}_s{0,1,2}.json` 共 12 个结果；实际存在 R1／R2 三种子共 6 个 `.pt`，`checkpoint_manifest.json` 记录哈希、训练时间、Torch 版本及训练 recipe。
- `gen_final_results.json` 含 21,000 条生成评估及 21 个 category 汇总；另含 `repro_check.json`、`traj_R1_s0.csv`、`traj_R2_s0.csv`。
- `dump/` 保存完整生成 JSONL，`maxlen400/` 保存长序列敏感性记录。

## 后续工作约定

- 不要混用 `dev_seq_em` 与 `gen_final_results` 的 `seq_em`：后者未标注 split，两套数字不能直接比较。`repro_check.json` 的 `pass=true` 也未附判定式。
- `gen_final_results.json` 引用 E0／E0W 的 `.pt`，但这些文件未出现在当前目录，无法在此核验；比较前后应保留 checkpoint／config hash 和模型、种子、extra 命名。
- R1／R2 的 dev 与生成结果属于不同评估记录，不能因同一目录而合并成单一结论；二进制 checkpoint 未反序列化。
