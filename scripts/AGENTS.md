# scripts

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

完整实验管线的脚本目录，覆盖数据下载与审计、SCAN／COGS 训练评估、gate 轨迹、因果停算、跨架构、运行时、latent、step-size、补充实验及论文一致性审计。

## 关键内容

- 盘点时共有 89 个 Python 脚本、3 个 Shell 脚本及 `__pycache__/`；关键组包括 `build_*_manifest.py`、`train_gate_base.py`、`run_cogs_*.py`、`gate_*.py`、`p2r*`、`p3r*`、`stage2_*` 和 `e1`–`e9`。
- `halting_lib.py` 与多个 `p2r*`、`p3r*`、`stage2_*` 文件是被其他脚本复用的实现；`verify_*.py` 和 `wrapup_consistency_audit.py` 用于一致性检查。
- `_tmp_*` 按 `docs/EXPERIMENT_MAP.md` 定位为留档草稿，不是推荐入口。

## 后续工作约定

- 这里不是只读工具集：部分脚本会下载数据、训练模型、删除或覆盖输出、启动服务及写日志。执行前必须阅读参数、输出路径和对应协议，并获得相应授权。
- 默认从仓库根目录运行；阶段 2/3 使用冻结 checkpoint 和 `configs/` manifest。脚本—输出—论文对应关系以 `docs/EXPERIMENT_MAP.md` 为导航，但该表不是逐文件产出证明，也不是穷举清单。
- 旧 P2 look-ahead 结论已被后续文档撤销，多条 CMA-ES 线标记为终止或 superseded；引用前必须读取对应审计，不能只看旧报告或文件名。
- 注意已知映射漂移：`maxlen400_sensitivity.py` 实际写 `runs/cogs/maxlen400/` 和 `results/cogs_maxlen400_sensitivity.csv`；`supp_figures.py` 的实际图片目录是 `paper/legacy_v0/acl/figures`；`e1_threshold_sweep.py` 主流程只写 JSON。
- `e8_test_gen_baselines.py` 读取官方 test/gen，`e9_stats_sensitivity.py` 读取已保存逐样本结果；二者未在映射表单列，使用前先查源码与 `docs/COGS_GEN_UNSEAL_CHECKLIST.md`。
