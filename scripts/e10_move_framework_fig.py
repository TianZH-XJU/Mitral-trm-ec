"""Move the framework figure* earlier so it floats to page 4 (user request).

Mechanism: the figure* source sat after the paragraph that typesets across
p3->p4, so it entered the float queue too late for p4's top and landed on p5.
Moving it to right after the Method section's opening paragraph (typeset
early on p3) queues it during p3's build; the earliest double-float slot is
then the top of page 4 - exactly where the architecture is discussed.
"""
from pathlib import Path

P = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main/paper/acl/main.tex")
s = P.read_text(encoding="utf-8")
B = chr(92)

fig_start = s.find(B + "begin{figure*}[t]")
fig_end = s.find(B + "end{figure*}", fig_start) + len(B + "end{figure*}")
assert fig_start > 0 and fig_end > fig_start
block = s[fig_start:fig_end]
assert "fig:framework" in block

# anchor: end of the Method opening paragraph (text ends with "...keeps these parameters fixed.")
anchor = "Every component below keeps these parameters fixed.\n"
apos = s.find(anchor)
assert apos > 0, "method intro paragraph end not found"
apos += len(anchor)

# remove from old position (also swallow the blank line after it)
rest = s[:fig_start] + s[fig_end:]
if s[fig_end:fig_end + 2] == "\n\n":
    rest = s[:fig_start] + s[fig_end + 2:]

# insert after the method intro paragraph + blank line
s2 = rest[:apos] + "\n" + block + "\n\n" + rest[apos:]
P.write_text(s2, encoding="utf-8", newline="\n")
print(f"figure* moved: from byte {fig_start} to after method intro (byte {apos})")
