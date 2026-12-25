"""Round 3: final numeric checks for GRU prose claims and KL ranges."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "runs/gate_exp/supp/e10_crossarch_official.json").read_text())
A = d["archs"]

g = A["gru"]["splits"]

# a. GRU test call ratios per seed (prose: 26% on test)
tr = {s: g["test"]["seeds"][s]["policies"]["halting"]["vs_forced_e3"]["call_ratio"] for s in "012"}
print("GRU test call ratios:", {k: f"{v*100:.1f}" for k, v in tr.items()})

# b. GRU test halting-vs-e1 deltas (prose: +0.33, -0.03, -0.07)
d1 = {s: g["test"]["seeds"][s]["policies"]["halting"]["vs_forced_e1"]["d_em_pp"] for s in "012"}
print("GRU test d(halt,e1):", d1)

# c. GRU gen call ratios vs e1 (prose: 60-64%)
gr = {s: g["gen"]["seeds"][s]["policies"]["halting"]["vs_forced_e1"]["call_ratio"] for s in "012"}
print("GRU gen call ratios vs e1:", {k: f"{v*100:.0f}" for k, v in gr.items()})

# d. GRU gen s0 McNemar at margin 0 (prose: 12 lost, none gained)
p0 = g["gen"]["seeds"]["0"]["policies"]["halting"]["vs_forced_e3"]
print("GRU gen s0 margin0:", p0["verdict_margin_0"], "mcnemar", p0["mcnemar"])

# s1 margin 0 verdict
print("GRU gen s1 margin0:", g["gen"]["seeds"]["1"]["policies"]["halting"]["vs_forced_e3"]["verdict_margin_0"])

# e. GRU test random EM range (prose: collapses to 91.2-93.8% on test)
ems = []
for s in "012":
    pol = None
    for pname, p in g["test"]["seeds"][s]["policies"].items():
        if "random" in pname.lower():
            pol = p
    if pol is None:
        print("no random policy in GRU test seed", s)
        continue
    e3 = g["test"]["seeds"][s]["policies"]["forced_e3"]["exact_match_pct"]
    ems.append(e3 + pol["vs_forced_e3"]["d_em_pp"])
print("GRU test random EMs:", [f"{v:.1f}" for v in ems])

# f. all-arch KL exit call ranges vs e3 (prose L45: 48-77%; L600: fixed = 53-77)
kall, kfix = [], []
for arch in A:
    for split, sd in A[arch]["splits"].items():
        for seed, sed in sd["seeds"].items():
            for pname, pol in sed["policies"].items():
                if pname.startswith("kl_exit") and pol.get("vs_forced_e3"):
                    r = pol["vs_forced_e3"]["call_ratio"] * 100
                    kall.append(r)
                    if "fixed" in pname:
                        kfix.append(r)
print(f"KL all: {min(kall):.0f}-{max(kall):.0f}% (n={len(kall)})  |  KL fixed only: {min(kfix):.0f}-{max(kfix):.0f}%")

# g. e1-vs-e3 on GRU gen (prose: e1 loses 0.8-5.0pp)
lose = []
for s in "012":
    p = g["gen"]["seeds"][s]["policies"]["forced_e1"]["vs_forced_e3"]
    lose.append(-p["d_em_pp"])
print("GRU gen e1 loses:", [f"{v:.2f}" for v in lose])
