# reference/TinyRecursiveModels/config/arch

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

可动态实例化的模型变体及 ACT 损失参数配置。

## 关键内容

- `hrm.yaml`、`transformers_baseline.yaml`、`trm.yaml`、`trm_hier6.yaml`、`trm_singlez.yaml` 分别对应 HRM、Transformer 基线、TRM、六潜变量和单 `z_L` 变体。

## 后续工作约定

- `name` 使用 `模块@类名` 动态加载。三份 TRM YAML 的可见超参数基本相同，主要区别是实现指向；修改必须同步源码类、carry 结构、损失头和评估器输出契约。
