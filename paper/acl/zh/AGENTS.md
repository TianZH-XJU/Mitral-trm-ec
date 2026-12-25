# paper/acl/zh

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

TRACER 中文并行稿及其独立编译环境、文献和生成物。

## 关键内容

- `zh_main.tex`、`references.bib`、`acl_natbib.bst` 是源文件；`zh_main.pdf` 及 aux／bbl／blg／log／out 是生成物。
- 通过 `\graphicspath{{../figures/}}` 复用上级图片；盘点时统计为 128 个 BibTeX 条目、57 个唯一引用键。

## 后续工作约定

- 中文稿使用 `ctexart`，现有日志显示由 XeLaTeX 编译，不能直接套用英文 pdfLaTeX 流程。
- 中英文版本可能存在漂移：以英文 `paper/acl/main.tex` 为准（中文版由 `scripts/_build_zh.py` 从英文源再生成）；官方 test／gen 结果以英文稿 Table 4 为准。修改时应同时核对中英文 claims、表格编号、图片和参考文献。
- 现有 `zh_main.log` 记录 10 页、2 次 overfull 和字体替换，与 `report.md` 的 21 页说明不同。修改时应同时核对中英文 claims、表格编号、图片和参考文献。
