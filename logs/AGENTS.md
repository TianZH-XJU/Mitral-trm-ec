# logs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

实验控制台输出和完成标记的生成日志目录，不是原始数据、发布权重或权威汇总表。

## 关键内容

- 盘点时为扁平目录，共 62 个 `.log` 和 3 个 `.done`：`runs_gate2conf.done`、`runs_pilot.done`、`runs_screening.done`。
- 覆盖 SCAN、COGS、gate、CMA-ES、P1–P5 及 E8 等阶段；例如 `runs_screening.log`、`runs_cogs_multi.log`、`e8_test_gen_baselines.log`。

## 后续工作约定

- 日志同时包含成功、失败和重跑痕迹：`runs_gate1.log` 含 `FAIL`，多份 P2／P3 日志含 Traceback；`.done` 的 `ALLDONE` 也不能替代结果校验。
- 应以对应 JSON／CSV、checkpoint 哈希和最新审计交叉确认，不手工改写历史日志。`e8_test_gen_baselines.log` 含本机绝对路径，对外分享前需检查路径及环境信息泄露。
