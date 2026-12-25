# 项目根目录（Mitral-trm-ec-main）

本文件是全仓工作入口；子目录的 `AGENTS.md` 只补充局部约定。

## 目录职责

TRACER 项目的全仓入口，研究递归序列模型的 token 级分析、因果停算、执行调用审计与潜在更新策略。仓库同时包含可安装公共包、最小复现、完整实验管线、论文源稿、数据及历史实验产物。

## 关键内容

- `README.md` 是项目概览；`pyproject.toml` 和 `environment*`、`setup_env.*` 负责包装与环境。
- `tracer/` 是公共包；`src/` 是实验模型、数据和训练代码；根目录 `data.py`、`model.py`、`evaluate.py`、`train_baselines.py` 是独立的旧版 Phase 1 SCAN 基线。
- `reproduce/` 提供最小 CPU 复现；`scripts/` 是完整实验管线；`docs/EXPERIMENT_MAP.md` 记录脚本、输出和论文图表的对应关系。
- 当前英文论文入口是 `paper/acl/main.tex`；盘点时 `paper-new/acl/` 为空，`paper/legacy_v0/` 仅作历史归档。
- `configs/` 保存数据与分组清单，`checkpoints/` 保存发布权重；`data/`、`runs/`、`results/`、`logs/` 分别保存数据和生成产物；`reference/` 是独立第三方材料。

## 后续工作约定

- 修改前阅读根目录及最近上级的 `AGENTS.md`，先检查 Git 状态并保留已有工作树修改；不要用生成说明覆盖用户代码或论文修改。
- 项目脚本默认从仓库根目录运行。阶段 2/3 应使用冻结 checkpoint 和 `configs/` manifest；不得用 test/gen 调参。较新记录显示 test/gen 已被评估使用，新增确认前必须先核对最新数据使用台账。
- 根目录旧模型与 `src/` 模型的结构、状态字典及 `k`／`extra_loops` 语义不能直接互换，禁止跨加载 checkpoint；`tracer` 包本身不 import `src`。
- 论文修改以 `paper/acl/main.tex` 为当前英文源稿，不把 `paper/main.tex` 的 TODO 骨架、旧稿或历史报告当作当前版本；不要依据旧报告自行重建空目录中的稿件。
- 不手工编辑实验输出、日志、发布权重或第三方快照；确需重建时通过获授权的脚本写入新位置，并保留输入、哈希和旧版本。第三方代码与数据保留各自许可。
- `PROJECT_PLAN.md` 声明替代 `ARCHIVE_plan_v1.md`；`NOTES.md` 是含修正和撤回的长期日志。引用结论前须追溯最新更正、审计及原始产物。
- 文档测试命令为 `python -m unittest tests.test_tracer -v`。盘点时静态清点为 31 个测试方法，而 README 仍写 25；本轮文字整理未运行测试。
- `setup_env.sh`／`setup_env.bat` 会创建或更新环境、安装包并运行测试，不是只读检查；`requirements.lock.txt` 未列 `pycma`，不能视为完整实验环境的等价锁定。
- 本轮说明依据目录文本与文件名整理，未重新运行实验、反序列化模型、重算哈希或读取大型二进制内容；相关状态是盘点快照，不是新的实验结论。
