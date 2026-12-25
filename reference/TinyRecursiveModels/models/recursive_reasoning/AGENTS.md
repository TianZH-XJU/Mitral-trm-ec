# reference/TinyRecursiveModels/models/recursive_reasoning

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

HRM、Transformer 基线及三个 TRM 实验变体的实现目录。

## 关键内容

- `hrm.py` 使用独立 H／L 层级；`transformers_baseline.py` 去除层级和内部循环；`trm.py`、`trm_hier6.py`、`trm_singlez.py` 分别实现共享网络、六个 `z_L` 和单个 `z_L`。

## 后续工作约定

- 三个 TRM 文件使用相同类名，必须依靠模块路径区分。`trm_hier6.py` 的六状态及索引硬编码，修改 `L_cycles` 前需复核。
- 盘点时发现三份 TRM 的 `no_ACT_continue=False` 分支存在 `target_q_continue` 元组解包与 `self.inner()` 返回值不一致的静态问题；启用前必须重新检查，本轮未执行验证或修复。
