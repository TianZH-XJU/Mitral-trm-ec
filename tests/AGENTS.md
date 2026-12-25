# tests

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

`tracer` 公共包的单元测试目录，不是全仓库回归套件。

## 关键内容

- `test_tracer.py` 含 `ToyEncoder`、`ToyModel` 以及 Halting、Bootstrap、Transition、Latent、StepScale 五组测试。
- `__init__.py` 使测试可按包模块引用；`__pycache__/` 保存测试字节码缓存。

## 后续工作约定

- 文档约定从仓库根目录运行 `python -m unittest tests.test_tracer -v`；本轮未执行，不能据此声称测试通过。
- 盘点时静态清点共有 31 个测试方法，README 和安装说明中的“25 tests”不一致；更新文档或测试后应同步核对数量。
- `ToyModel` 故意模拟 `src.RecursiveSeq2Seq` 的属性布局以测试 `GRUOps`。核心约定包括批次切分不变性、逐行参考解码、阈值单调性、hook 审计、group 完整性和非劣效判定。
- 当前测试未覆盖 `tracer.data`、`src/` 或根目录旧版代码，不能把通过结果外推为全仓正确。
