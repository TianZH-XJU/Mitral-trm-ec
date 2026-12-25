"""Replace TAB bytes in the candidate tex with backslashes (TAB+imes -> \\times)."""
from pathlib import Path

p = (Path(__file__).resolve().parents[1] / "paper" / "acl" /
     "review_text_h" / "main.tex")
data = p.read_bytes()
n = data.count(b"\t")
print("TABs found:", n)
fixed = data.replace(b"\times", b"\\times")
print("after fix:", fixed.count(b"\t"))
p.write_bytes(fixed)
