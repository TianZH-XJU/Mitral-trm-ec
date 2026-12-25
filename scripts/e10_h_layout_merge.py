"""Cycle H layout fix (user-approved option 1):
 1. Merge tab:testgen into tab:crossarch: insert a Delta-e1 column (24 values
    from e10_crossarch_official.json, halting vs forced_e1).
 2. Delete the tab:testgen table block; retarget its two references.
 3. Move tab:nigrid to the appendix, after tab:baselines.
Run from repo root: python scripts/e10_h_layout_merge.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper/acl/review_text_h/main.tex"
E10 = ROOT / "runs/gate_exp/supp/e10_crossarch_official.json"

s = TEX.read_text(encoding="utf-8")
BS = "\\"
orig_len = len(s)

# ---- 1. delta-e1 lookup -----------------------------------------------------
d = json.loads(E10.read_text())
A = d["archs"]

def de1(arch, split, seed):
    return A[arch]["splits"][split]["seeds"][seed]["policies"]["halting"]["vs_forced_e1"]["d_em_pp"]

ARCHKEY = {"GRU": "gru", "Vanilla RNN": "rnn", "LSTM": "lstm", "Transformer": "tfm"}

def fmt(v):
    return f"{v:+.2f}".replace("-", "$-$") if v < 0 else f"$+{v:.2f}$".replace("$+", "$+")

def fmt_pp(v):
    # match the table's existing style: bare signed numbers like +0.33 / -0.06
    t = f"{v:+.2f}"
    return t

# ---- 2. crossarch: header + rows + caption ---------------------------------
old_header = (r"Arch & Split & $e_1$ & $e_3$ & Halt & $\Delta_{e_3}$ [95\% CI] & NI$_{-0.5}$ & Calls & NI$_{0}$ \\")
new_header = (r"Arch & Split & $e_1$ & $e_3$ & Halt & $\Delta_{e_3}$ [95\% CI] & $\Delta_{e_1}$ & Calls & NI$_{-0.5}$ & NI$_{0}$ \\")
assert s.count(old_header) == 1, "crossarch header not unique"
s = s.replace(old_header, new_header)

# body rows: insert delta-e1 after the CI cell (cell index 5)
lines = s.split("\n")
n_rows = 0
for i, ln in enumerate(lines):
    m = re.match(r"^(GRU|Vanilla RNN|LSTM|Transformer) (s\d) & (test|gen) & (.+)$", ln)
    if not m or "$\\checkmark$ &" not in ln and "$\\times$ &" not in ln and "$?$ &" not in ln:
        continue
    arch, seed, split, rest = m.group(1), m.group(2), m.group(3), m.group(4)
    cells = ln.split(" & ")
    # cells: [arch seed, split, e1, e3, halt, dCI, NI, calls, NI0]
    assert len(cells) == 9, f"unexpected cell count: {len(cells)} in {ln[:60]}"
    val = fmt_pp(de1(ARCHKEY[arch], split, seed[-1]))
    cells.insert(6, val)
    lines[i] = " & ".join(cells)
    n_rows += 1
assert n_rows == 24, f"expected 24 rows, patched {n_rows}"
s = "\n".join(lines)

old_cap = r"Same frozen thresholds as Table~\ref{tab:testgen}; matched baselines are calibrated on training examples only; Calls is the call count as \% of forced $e_3$."
new_cap = r"Same frozen thresholds as Table~\ref{tab:halt12}; $\Delta_{e_1}$ is the point estimate of halting minus forced $e_1$; matched baselines are calibrated on training examples only; Calls is the call count as \% of forced $e_3$."
assert s.count(old_cap) == 1, "crossarch caption fragment not unique"
s = s.replace(old_cap, new_cap)

# ---- 3. delete the tab:testgen block ---------------------------------------
def extract_block(s, label, sentinel):
    """Return (block, s_without_block) for the table environment containing label."""
    lp = s.find("\\label{" + label + "}")
    assert lp > 0, f"label {label} not found"
    bstart = s.rfind("\\begin{table}[t]", 0, lp)
    bend = s.find("\\end{table}", lp)
    assert bstart > 0 and bend > lp, f"environment bounds for {label}"
    block = s[bstart:bend + len("\\end{table}")]
    assert sentinel in block, f"sentinel missing in {label} block"
    return block, s[:bstart] + s[bend + len("\\end{table}"):]

block, s = extract_block(s, "tab:testgen", "GRU seeds")
assert len(block) < 2600, "unexpected testgen block"
s = s.replace(block + "\n\n", "", 1) if s.count(block + "\n\n") else s.replace(block, "", 1)

# ---- 4. retarget the prose reference ---------------------------------------
old_p = r"Table~\ref{tab:testgen} moves the comparison to the official splits for the GRU."
new_p = r"Table~\ref{tab:crossarch} moves the comparison to the official splits, first for the GRU."
assert s.count(old_p) == 1, "testgen prose ref not unique"
s = s.replace(old_p, new_p)
assert "tab:testgen" not in s, "dangling tab:testgen reference remains"

# ---- 5. move tab:nigrid to the appendix ------------------------------------
nigrid, s = extract_block(s, "tab:nigrid", "Non-inferiority of halting")
assert "zero discordant" in nigrid

anchor = r"Table~\ref{tab:baselines} lists the per-architecture baseline outlines on the official splits; every number is generated from the stored per-sample records."
assert s.count(anchor) == 1, "appendix intro sentence not unique"
new_anchor = r"Table~\ref{tab:baselines} lists the per-architecture baseline outlines on the official splits, and Table~\ref{tab:nigrid} recomputes every halting verdict at five margins; every number is generated from the stored per-sample records."
s = s.replace(anchor, new_anchor)

# insert nigrid after the baselines table's \end{table}
bpos = s.find(r"\label{tab:baselines}")
assert bpos > 0
bend = s.find(r"\end{table}" + "\n", bpos)
assert bend > 0
insert_at = bend + len(r"\end{table}" + "\n")
s = s[:insert_at] + "\n" + nigrid.rstrip("\n") + "\n" + s[insert_at:]

TEX.write_text(s, encoding="utf-8", newline="\n")
print(f"OK: 24 delta-e1 cells inserted; testgen removed ({len(block)} bytes); nigrid moved ({len(nigrid)} bytes); net {len(s)-orig_len:+d} bytes")
