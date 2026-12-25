"""Check every caption in the candidate for brace/math balance."""
from pathlib import Path

p = (Path(__file__).resolve().parents[1] / "paper" / "acl" /
     "review_text_h" / "main.tex")
lines = p.read_text(encoding="utf-8").split("\n")
bs = chr(92)

for i, line in enumerate(lines, 1):
    if "caption{" in line:
        depth = 0
        dollars = 0
        started = False
        for ch in line:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
            elif ch == "$":
                dollars += 1
        ok = (depth == 0) and (dollars % 2 == 0)
        if not ok:
            print(f"line {i}: depth={depth} dollars={dollars} :: "
                  f"{line[:150]}")
print("scan done")
