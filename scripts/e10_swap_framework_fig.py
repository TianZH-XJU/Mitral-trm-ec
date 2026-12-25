"""Replace the paper's Figure 1 (framework, TikZ) with the user-supplied v2 block.

The v2 block (TRACER_revised_figure_block_v2.tex) is wrapper-compatible:
same figure* + resizebox wrapper, same caption text, same label fig:framework.
Only the tikz body differs. Swap the whole figure* environment.
"""
from pathlib import Path

ROOT = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main")
paper = ROOT / "paper/acl/main.tex"
block_path = ROOT / "_incoming/figv2/TRACER_revised_figure_block_v2.tex"

s = paper.read_text(encoding="utf-8")
block = block_path.read_text(encoding="utf-8").strip()

B = chr(92)  # backslash
start_tok = B + "begin{figure*}[t]"
end_tok = B + "end{figure*}"

start = s.find(start_tok)
assert start > 0, "figure* start not found"
end = s.find(end_tok, start)
assert end > start, "figure* end not found"
end += len(end_tok)
old_block = s[start:end]

# sanity: right block, right structure
assert "tikzpicture" in old_block, "old block lacks tikzpicture"
assert "fig:framework" in old_block, "old block lacks label"
assert block.startswith(start_tok), "new block wrapper mismatch"
assert block.endswith(end_tok), "new block wrapper mismatch"
assert "fig:framework" in block, "new block lacks label"
assert "TRACER measures recursive trajectories" in block, "new block lacks caption"
assert "documentclass" not in block, "new block accidentally contains preamble"

# report difference size
old_lines = set(old_block.splitlines())
new_lines = set(block.splitlines())
print(f"old block: {len(old_block)} bytes, {len(old_block.splitlines())} lines")
print(f"new block: {len(block)} bytes, {len(block.splitlines())} lines")
print(f"changed lines: {len(old_lines ^ new_lines)}")

s = s[:start] + block + s[end:]
paper.write_text(s, encoding="utf-8", newline="\n")
print("figure block swapped OK")
