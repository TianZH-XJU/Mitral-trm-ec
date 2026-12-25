"""Round 2: precise checks for the four open discrepancies."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "runs/gate_exp/supp/e10_crossarch_official.json").read_text())
archs = d["archs"]

def seed_items(arch):
    for split, sd in archs[arch]["splits"].items():
        for seed, sed in sd["seeds"].items():
            yield split, seed, sed

def verdict(pol, key="vs_forced_e3"):
    v = pol[key]["verdict_margin_m0.5pp"]
    if v in ("non-inferior", "ni"):
        return "ni"
    return v

# A. verdict values inventory
vals = set()
for arch in archs:
    for split, seed, sed in seed_items(arch):
        vals.add(sed["policies"]["halting"]["vs_forced_e3"]["verdict_margin_m0.5pp"])
print("verdict values:", vals)

# B. NI counts with proper mapping
counts = {}
for arch in archs:
    c = {}
    for split, seed, sed in seed_items(arch):
        v = verdict(sed["policies"]["halting"])
        c[v] = c.get(v, 0) + 1
    counts[arch] = c
print("NI counts:", counts)

# C. abstract 26-36%: restricted to NI-or-better pairs (GRU all, LSTM all, RNN minus test s2)
ratios_ni = []
for arch in ("gru", "lstm"):
    for split, seed, sed in seed_items(arch):
        ratios_ni.append(sed["policies"]["halting"]["vs_forced_e3"]["call_ratio"])
for split, seed, sed in seed_items("rnn"):
    if verdict(sed["policies"]["halting"]) in ("ni", "better"):
        ratios_ni.append(sed["policies"]["halting"]["vs_forced_e3"]["call_ratio"])
print(f"NI-set call ratio vs e3: {min(ratios_ni)*100:.1f}%-{max(ratios_ni)*100:.1f}% (abstract claims 26-36)")

# D. random halting per arch
for arch in archs:
    rnd = []
    for split, seed, sed in seed_items(arch):
        for pname, pol in sed["policies"].items():
            if "random" in pname.lower() and pol.get("vs_forced_e3"):
                rnd.append((split, seed, -pol["vs_forced_e3"]["d_em_pp"]))
    if rnd:
        lo = min(r[2] for r in rnd); hi = max(r[2] for r in rnd)
        print(f"random collapse {arch}: {lo:.1f}-{hi:.1f} pp over {len(rnd)} runs")

# E. KL fixed across GRU + TFM
for arch in ("gru", "tfm"):
    fixed = []
    for split, seed, sed in seed_items(arch):
        pol = sed["policies"].get("kl_exit_fixed_5e-4")
        if pol and pol.get("vs_forced_e3"):
            fixed.append((split, seed, pol["vs_forced_e3"]["call_ratio"], pol["vs_forced_e3"]["d_em_pp"], verdict(pol)))
    if fixed:
        lo = min(f[2] for f in fixed); hi = max(f[2] for f in fixed)
        print(f"KL fixed {arch}: calls {lo*100:.0f}%-{hi*100:.0f}%  deltas {min(f[3] for f in fixed):+.2f}..{max(f[3] for f in fixed):+.2f}")
        for f in fixed:
            print(f"   {f[0]} s{f[1]}: {f[2]*100:.0f}% {f[3]:+.2f}pp {f[4]}")

# F. TFM s1 verdicts (the 'indistinguishable/better' seed)
for split in ("test", "gen"):
    pol = archs["tfm"]["splits"][split]["seeds"]["1"]["policies"]["halting"]["vs_forced_e3"]
    print(f"TFM s1 {split}: d {pol['d_em_pp']:+.2f} ci {pol['ci95_pp']} verdict {verdict(pol)}")

# G. forced e0 EM range (text: about 92%)
e0 = []
for arch in ("gru", "rnn", "lstm"):
    for split, seed, sed in seed_items(arch):
        e0.append(sed["policies"]["forced_e0"]["exact_match_pct"])
print(f"forced e0 EM rnn-family: {min(e0):.1f}-{max(e0):.1f}%")
