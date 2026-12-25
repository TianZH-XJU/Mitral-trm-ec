"""Generate the Cycle-H LaTeX table rows from the e10 results.

Reads the merged e10 report (default runs/gate_exp/supp/
e10_crossarch_official.json) plus its per-sample JSONL files and prints,

  * Table 4b -- cross-architecture official test/gen halting results
    (per seed-split: EM of halting / forced_e1 / forced_e3, diff CIs,
    calls, NI verdicts);
  * Table A  -- simple halting baselines vs the frozen rule (rnn/lstm
    test: gate0/entropy/margin/random; all archs: KL exits) on official
    splits;
  * Table B  -- NI margin-sensitivity grid rows for the new data (five
    margins, halting vs forced_e3, recomputed from per-sample records)
    with exact one-sided 95% upper bounds for zero-discordant rows.

Everything is generated from the stored numbers; no value is typed by
hand. tfm rows are emitted from whatever the report contains, so running
this script again after the tfm gen worker finishes completes the tables.

Usage:
  python scripts/e10_to_tables.py [--report PATH] [--outdir DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tracer import bootstrap, halting  # noqa: E402
from tracer.data import VerbSkeletonGrouper  # noqa: E402

SUPP = ROOT / "runs" / "gate_exp" / "supp"
ARCH_LABEL = {"gru": "GRU", "rnn": "Vanilla RNN", "lstm": "LSTM",
              "tfm": "Transformer"}
ARCHS = ("gru", "rnn", "lstm", "tfm")
MARGINS = (-1.0, -0.5, -0.25, -0.1, 0.0)


def ub_one_sided(n, alpha=0.05):
    """Exact one-sided 95% upper bound (pp) on a zero-count rate."""
    return (1.0 - alpha ** (1.0 / n)) * 100.0


def load_per_sample(report, arch, split, seed):
    """Per-sample records; the workers write
    {out_stem}_per_sample_{arch}_{split}_s{seed}.jsonl, where the stem
    already carries the arch (per-arch reports)."""
    base = Path(report).parent
    for stem in (f"e10_crossarch_official_{arch}",
                 "e10_crossarch_official"):
        cand = base / f"{stem}_per_sample_{arch}_{split}_s{seed}.jsonl"
        if cand.exists():
            return [json.loads(l) for l in
                    open(cand, encoding="utf-8") if l.strip()]
    return None


def groups_for(rows, grouper):
    return [grouper(r["src"]) for r in rows] if rows and "src" in rows[0] \
        else [r["group"] for r in rows]


def verdict_at_margin(em_a, em_b, groups, resamples, margin, seed):
    """NI verdict of a vs b at the margin, E8/E9 semantics verbatim
    (_verdict in e8/e10): non-inferior iff lo >= margin; worse iff hi < 0;
    otherwise inconclusive."""
    diff = (em_a - em_b) * 100.0
    res = bootstrap.group_cluster_bootstrap(
        diff, groups, resamples, seed)
    lo, hi = res["lo"], res["hi"]
    if lo >= margin:
        return "non-inferior", lo, hi
    if hi < 0:
        return "worse", lo, hi
    return "inconclusive", lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", default=str(SUPP / "e10_crossarch_official.json"))
    ap.add_argument("--outdir", default=str(SUPP))
    ap.add_argument("--resamples", type=int, default=20000)
    args = ap.parse_args()

    report = json.load(open(args.report, encoding="utf-8"))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # GRU's simple baselines (gate0/entropy/margin/random) live in the E8
    # report; e10 recomputes only the additions. Merge the two sources so
    # tab:baselines covers all four architectures uniformly.
    e8_path = SUPP / "e8_test_gen_baselines.json"
    e8_gru = {}
    if e8_path.exists():
        e8 = json.load(open(e8_path, encoding="utf-8"))
        # E8 evaluated only the GRU, so its report has top-level "splits"
        e8_gru = e8.get("splits", {})

    def policies_for_entry(arch, split, seed, pol):
        """(policy name -> policy dict) with GRU simple baselines spliced
        in from the E8 report so the aggregation covers them too."""
        if arch == "gru" and e8_gru:
            e8_pol = (e8_gru.get(split, {}).get("seeds", {})
                      .get(str(seed), {}).get("policies", {}))
            merged = dict(pol)
            for nm in ("gate0_only", "entropy_matched", "margin_matched",
                       "random_matched_0", "random_matched_1",
                       "random_matched_2"):
                if nm in e8_pol:
                    merged[nm] = e8_pol[nm]
            return merged
        return pol

    # ---- Table 4b: cross-architecture official-split halting ------------ #
    rows4b = []
    aggA = {}
    grid_rows = []
    for arch in ARCHS:
        if arch not in report["archs"]:
            continue
        adata = report["archs"][arch]
        for split in ("test", "gen"):
            if split not in adata["splits"]:
                continue
            sdata = adata["splits"][split]
            for seed, sd in sorted(sdata["seeds"].items()):
                pol = policies_for_entry(arch, split, seed, sd["policies"])
                h = pol["halting"]
                e1 = pol.get("forced_e1")
                e3 = pol.get("forced_e3")
                c3 = h.get("vs_forced_e3") or {}
                c1 = h.get("vs_forced_e1") or {}

                def vs_mark(v):
                    return {"non-inferior": r"$\checkmark$",
                            "worse": r"$	imes$",
                            "inconclusive": r"$?$"}.get(v, "--")

                line = (
                    f"{ARCH_LABEL[arch]} s{seed} & {split} & "
                    f"{e1['exact_match_pct']:.2f} & "
                    f"{e3['exact_match_pct']:.2f} & "
                    f"{h['exact_match_pct']:.2f} & "
                    f"{c3.get('d_em_pp', 0.0):+.2f} "
                    f"[{c3['ci95_pp'][0]:+.2f}, {c3['ci95_pp'][1]:+.2f}] & "
                    f"{vs_mark(c3.get('verdict_margin_m0.5pp', ''))} & "
                    f"{100.0 * c3.get('call_ratio', h['calls_per_example'] / max(e3['calls_per_example'], 1e-9)):.1f} & "
                    f"{vs_mark(c3.get('verdict_margin_0', ''))} \\\\")
                rows4b.append(line)

                # Table A data: collect per (arch, rule, split) across seeds;
                # rows are emitted after the loops so nothing is averaged
                # away (per-seed deltas and verdicts are kept side by side).
                def collect(rule_names, label):
                    ps_ = [pol.get(nm) for nm in rule_names]
                    ps_ = [p for p in ps_ if p]
                    if not ps_:
                        return
                    key = (arch, split, label)
                    slot = aggA.setdefault(key, {"ds": [], "vs": [],
                                                 "calls": [], "lo": [],
                                                 "hi": []})
                    p = ps_[0]
                    cv = p.get("vs_forced_e3") or {}
                    slot["ds"].append(cv.get("d_em_pp", 0.0))
                    slot["vs"].append(
                        cv.get("verdict_margin_m0.5pp", "--"))
                    slot["calls"].append(
                        100.0 * p["calls_per_example"] /
                        max(e3["calls_per_example"], 1e-9))
                    slot["lo"].append(cv.get("ci95_pp", [0, 0])[0])
                    slot["hi"].append(cv.get("ci95_pp", [0, 0])[1])

                if arch == "gru" or (arch in ("rnn", "lstm")
                                     and split == "test"):
                    # GRU: simple baselines from the E8 report (both
                    # splits); rnn/lstm: test only, per the approved matrix.
                    collect(["gate0_only"], "Gate 0 only")
                    collect(["entropy_matched"], "Entropy gate")
                    collect(["margin_matched"], "Margin gate")
                    collect([f"random_matched_{r}" for r in range(3)],
                            "Random$\\times$3")
                collect(["kl_exit_fixed_5e-4"], "KL exit $5{\\times}10^{-4}$")
                collect(["kl_exit_matched"], "KL exit matched")

                # Table B grid row: halting vs e3 at five margins, recomputed
                ps = load_per_sample(args.report, arch, split, seed)
                if ps is None:
                    continue
                em_h = np.array([r["pol"]["halting"][0] for r in ps], float)
                em_e3 = np.array([r["pol"]["forced_e3"][0] for r in ps], float)
                disc = int(np.sum(em_h != em_e3))
                n = len(ps)
                ub = ub_one_sided(n) if disc == 0 else None
                groups = [r["group"] for r in ps]
                cells = []
                for m in MARGINS:
                    v, lo, hi = verdict_at_margin(
                        em_h, em_e3, groups, args.resamples, m,
                        1000 + int(seed))
                    cells.append(v.replace("non-inferior", "ni")
                                 .replace("inconclusive", "inc"))
                grid_rows.append(
                    f"{ARCH_LABEL[arch]} s{seed} ({split}, $n$={n}) & "
                    f"{' & '.join(cells)} & "
                    f"{disc} discordant"
                    + (f"; UB $\\leq$ {ub:.4f}\\%" if ub else "") + r" \\")

    vs_mark = {"non-inferior": r"$\checkmark$", "worse": r"$\times$",
               "inconclusive": r"$?$"}
    rowsA = []
    for (arch, split, label), slot in sorted(aggA.items()):
        rowsA.append(
            f"{ARCH_LABEL[arch]} & {label} & {split} & "
            f"{'/'.join(f'{d:+.2f}' for d in slot['ds'])} & "
            f"[{min(slot['lo']):+.2f}, {max(slot['hi']):+.2f}] & "
            f"{min(slot['calls']):.0f}--{max(slot['calls']):.0f} & "
            + "".join(vs_mark.get(v, "--") for v in slot["vs"]) + r" \\")

    out = {"table4b_rows": rows4b, "tableA_rows": rowsA,
           "tableB_rows": grid_rows}
    path = outdir / "review_e10_latex_rows.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, allow_nan=False)

    print("== Table 4b (cross-arch official splits) ==")
    for r in rows4b:
        print(r)
    print(f"\n== Table A (baselines + KL exits), {len(rowsA)} rows ==")
    for r in rowsA:
        print(r)
    print(f"\n== Table B (five-margin grid), {len(grid_rows)} rows ==")
    for r in grid_rows:
        print(r)
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
