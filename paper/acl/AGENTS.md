# paper/acl

本文件补充当前目录的职责与工作约定；同时适用上级目录的 `AGENTS.md`。

## 目录职责

当前英文 ACL review 稿、官方模板、参考文献、编译产物及修改／审计说明的集合目录。

## 关键内容

- 源稿与文献为 `main.tex`、`references.bib`；说明为 `README.md`、`COMPILE.md`、`report.md`、`formatting.md`。
- `acl.sty`、`acl_latex.tex`、`acl_natbib.bst` 是官方模板材料，其中 `acl_latex.tex` 是官方示例，不是 TRACER 稿。
- `figures/` 和 `zh/` 分别保存共用图片与中文稿；`main.pdf`、`main_pdf.txt`、aux／bbl／blg／log／out、`.fdb_latexmk`、`.fls` 等是生成物。
- 盘点时英文源码无 TODO、无 `\appendix`，含一张内联 TikZ framework、两个 PNG 引用和 9 个表格标签；文本统计为 129 个 BibTeX 条目、61 个唯一引用键。

## 后续工作约定

- 正文修改集中在 `main.tex`，文献修改集中在 `references.bib`；按 README 要求不编辑 `acl.sty` 和 `acl_natbib.bst`。review 模式保持匿名，页数、附录和格式以目标会议当期 CFP 为准。
- `COMPILE.md` 的 8 页、14 条引用、4 张 PNG 等描述与当前源稿及日志不一致；现有 `main.log` 记录 11 页、1 次 overfull 和字体替换。编译前应重新核对工具链和当前源码，不能把旧说明当作保证。
- 历史润色报告 `report.md` 与 C–H 周期构建工作区已移入 `archive/`（`2026-12_process_docs/root/` 与 `2026-12_paper_acl_workspaces/`）；其页数、文献数与表号描述以当前 `main.tex` 与编译日志为准。
- 不手工编辑 PDF、aux、bbl、log、fdb_latexmk 或 fls。当前 `main.tex` 与 `main.pdf` 的同步性未验证，`main_pdf.txt` 也不是可靠的当前源码镜像。
- 修改前先检查 Git 状态：盘点时本目录已有若干论文源文件和编译产物的未提交修改，后续工作不得覆盖或代为提交这些修改。
