"""Cycle H: verify every inline number in candidate main.tex against evidence JSON.

Checks:
 1. Call-ratio ranges (abstract 26-36% official; 26-32% subset from Table 3).
 2. TFM worse-pair loss range (text claims 0.7-2.6pp).
 3. NI verdict counts per arch (GRU 6/6, LSTM 6/6, RNN 5/6, TFM 1 NI + 1 inc + 4 worse).
 4. Zero-discordant pairs list (GRU test s0, GRU gen s2, 5 of 6 LSTM pairs).
 5. GRU test halting-vs-e1 call ratio ~ half.
 6. KL-exit fixed-delta call range (text: 53-77%) and matched-delta GRU (3/6 worse at 50-51%).
 7. Random-halting collapse range (text: 9.8-31pp below e3).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "runs/gate_exp/supp/e10_crossarch_official.json").read_text())
archs = d["archs"]

issues = []

def seed_items(arch):
    for split, sd in archs[arch]["splits"].items():
        for seed, sed in sd["seeds"].items():
            yield split, seed, sed

# 1. call ratios vs e3 (official splits), halting policy
ratios = {}
for arch in archs:
    for split, seed, sed in seed_items(arch):
        pol = sed["policies"].get("halting")
        if pol and pol.get("vs_forced_e3"):
            ratios.setdefault(arch, []).append(pol["vs_forced_e3"]["call_ratio"])
for arch, rs in ratios.items():
    print(f"call_ratio vs e3 {arch}: {min(rs):.3f}-{max(rs):.3f} (n={len(rs)})")
official_all = [r for rs in ratios.values() for r in rs]
print(f"official combined: {min(official_all)*100:.1f}%-{max(official_all)*100:.1f}%  (abstract claims 26-36%)")

# 2. TFM worse-pair losses
tfm_losses = []
for split, seed, sed in seed_items("tfm"):
    pol = sed["policies"]["halting"]["vs_forced_e3"]
    if pol["verdict_margin_m0.5pp"] == "worse":
        tfm_losses.append(-pol["d_em_pp"])
print(f"TFM worse-pair losses: {min(tfm_losses):.2f}-{max(tfm_losses):.2f} pp (text claims 0.7-2.6)")

# 3. NI verdict counts
counts = {}
for arch in archs:
    c = {"ni": 0, "worse": 0, "inconclusive": 0}
    for split, seed, sed in seed_items(arch):
        v = sed["policies"]["halting"]["vs_forced_e3"]["verdict_margin_m0.5pp"]
        c[v if v in c else "inconclusive"] += 1
    counts[arch] = c
print("NI counts (halting vs e3, margin -0.5pp):", counts)

# 4. zero-discordant pairs (halting vs e3)
zero = []
for arch in archs:
    for split, seed, sed in seed_items(arch):
        if sed["policies"]["halting"]["vs_forced_e3"]["mcnemar"]["n_discordant"] == 0:
            zero.append(f"{arch} {split} s{seed}")
print("zero-discordant pairs:", zero)

# 5. GRU test halting-vs-e1 call ratio
g = archs["gru"]["splits"]["test"]["seeds"]
gr = [g[s]["policies"]["halting"]["vs_forced_e1"]["call_ratio"] for s in g]
print(f"GRU test call ratio vs e1: {min(gr):.3f}-{max(gr):.3f} (text: about half)")

# 6. KL-exit policies (find policy names)
names = set()
for split, seed, sed in seed_items("gru"):
    names |= set(sed["policies"].keys())
print("gru policy names:", sorted(names))
for pname in sorted(names):
    if "kl" in pname.lower():
        vals = []
        for split, seed, sed in seed_items("gru"):
            pol = sed["policies"].get(pname)
            if pol and pol.get("vs_forced_e3"):
                vals.append((split, seed, pol["vs_forced_e3"]["call_ratio"], pol["vs_forced_e3"]["d_em_pp"], pol["vs_forced_e3"]["verdict_margin_m0.5pp"]))
        print(f"{pname}:")
        for v in vals:
            print(f"   {v[0]} s{v[1]}: calls {v[2]*100:.0f}%  d {v[3]:+.2f}pp  {v[4]}")

# 7. random halting collapse
rnd = []
for arch in archs:
    for split, seed, sed in seed_items(arch):
        for pname, pol in sed["policies"].items():
            if "random" in pname.lower() and pol.get("vs_forced_e3"):
                rnd.append(-pol["vs_forced_e3"]["d_em_pp"])
if rnd:
    print(f"random collapse vs e3: {min(rnd):.1f}-{max(rnd):.1f} pp (text claims 9.8-31)")
