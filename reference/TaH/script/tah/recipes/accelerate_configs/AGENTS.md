# reference/TaH/script/tah/recipes/accelerate_configs

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TaH Distributed／DeepSpeed 启动配置目录。

## 关键内容

- `zero2.yaml`、`zero3.yaml` 均为本地机器、BF16、DeepSpeed 配置，当前 YAML 写 `num_processes: 4`。

## 后续工作约定

- ZeRO-2／3 的内存与通信取舍见 recipes README；不要把 README 中的八 GPU 示例直接当作该 YAML 的实际进程数。
