"""Evaluate causal halting on a recursive GRU checkpoint.

For every policy (forced depth 0, 1 and 3, and threshold halting) the script
decodes a sample of the COGS development set, counts the executed calls
through forward hooks, checks the audit identities, tests halting for
non-inferiority against forced depth 3, and reports the depth transitions.

    python reproduce/halting_eval.py --seed 0                # released checkpoint, 500 dev examples
    python reproduce/halting_eval.py --seed 0 --n 3000       # the whole development set
    python reproduce/halting_eval.py --ckpt reproduce/output/ckpt.pt --vocab reproduce/output/vocab.json

``--seed`` selects the released ``checkpoints/R2_s{seed}.pt``; these are the
GRU seeds of the paper, so ``--n 3000`` reproduces the GRU rows of the
paper's dev-set confirmation (exact match, call ratio and the NI verdict).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_cogs import load_cogs  # noqa: E402
from data_scan import BOS, EOS, PAD, to_ids  # noqa: E402
from model_recursive import RecursiveSeq2Seq  # noqa: E402
from model_seq2seq import ids_to_tokens  # noqa: E402
from tracer import bootstrap, halting, transitions  # noqa: E402
from tracer.data import VerbSkeletonGrouper  # noqa: E402

DEPTHS = (0, 1, 3)
MARGIN_PP = -0.5          # non-inferiority margin, in percentage points


def load_model(ckpt, vocab):
    v = json.load(open(vocab, encoding="utf-8"))
    src_stoi = {t: i for i, t in enumerate(v["src_itos"])}
    tgt_stoi = {t: i for i, t in enumerate(v["tgt_itos"])}
    model = RecursiveSeq2Seq(len(v["src_itos"]), len(v["tgt_itos"]), 64, 128, max_extra=3)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval(), src_stoi, tgt_stoi, v["tgt_itos"]


def run_policy(model, batches, tgt_stoi, tgt_itos, policy):
    """Decode every batch under ``policy``.

    Returns exact match per example, executed calls per example, whether the
    hook audit passed on every batch, the summed hook counts, and token-level
    correctness of shape (n_tokens, len(DEPTHS)) for one forced run.
    """
    decoder = halting.CausalHaltingDecoder(halting.GRUOps(model), policy, max_len=200)
    em, n_cell, token_correct = [], [], []
    audit, passed = {"base": 0, "refine": 0}, True
    for srcs, golds in batches:
        run = decoder.decode(srcs, bos=BOS, eos=EOS, pad=PAD, record_preds=True)
        passed = passed and run.audit_passed
        for name in audit:
            audit[name] += run.audit[name]
        for res, gold in zip(run.results, golds):
            em.append(float(ids_to_tokens(res.tokens, tgt_itos) == gold))
            n_cell.append(res.n_cell)
            gold_ids = [tgt_stoi.get(t, 3) for t in gold] + [EOS]
            for pos, g in enumerate(gold_ids):
                row = []
                for d in DEPTHS:
                    pred = res.preds[d][pos] if pos < len(res.preds[d]) else -1
                    row.append(float(pred == g))
                token_correct.append(row)
    return np.array(em), np.array(n_cell), passed, audit, np.array(token_correct)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), default=None,
                    help="released GRU seed")
    ap.add_argument("--ckpt", default=None, help="own checkpoint (with --vocab)")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--dev", default=str(ROOT / "data" / "cogs" / "dev.tsv"))
    ap.add_argument("--train", default=str(ROOT / "data" / "cogs" / "train.tsv"),
                    help="training split, only read for the bootstrap group keys")
    ap.add_argument("--n", type=int, default=500, help="dev examples to use (0 = all)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tau0", type=float, default=0.85)
    ap.add_argument("--tau1", type=float, default=0.90)
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--out", default=None, help="write the results to this JSON file")
    args = ap.parse_args()
    if args.seed is None and not (args.ckpt and args.vocab):
        ap.error("give --seed, or both --ckpt and --vocab")

    ckpt = args.ckpt or ROOT / "checkpoints" / f"R2_s{args.seed}.pt"
    vocab = args.vocab or ROOT / "checkpoints" / "vocab.json"
    model, src_stoi, tgt_stoi, tgt_itos = load_model(ckpt, vocab)

    dev = load_cogs(args.dev)
    if 0 < args.n < len(dev):
        dev = random.Random(0).sample(dev, args.n)
    batches = [([to_ids(s, src_stoi) for s, _, _ in chunk], [t for _, t, _ in chunk])
               for i in range(0, len(dev), args.batch)
               for chunk in [dev[i:i + args.batch]]]
    # Bootstrap clusters: verb-skeleton keys derived from the training split
    # only, exactly as in the paper.
    grouper = VerbSkeletonGrouper(load_cogs(args.train))
    groups = [grouper(s) for s, _, _ in dev]
    print(f"{len(dev)} dev examples in {len(set(groups))} groups")

    policies = {
        "forced_e0": halting.ForcedPolicy(0),
        "forced_e1": halting.ForcedPolicy(1),
        "forced_e3": halting.ForcedPolicy(3),
        "halting": halting.ThresholdPolicy("top1", args.tau0, "top1", args.tau1),
    }
    table, cache, token_correct = {}, {}, None
    for name, policy in policies.items():
        t0 = time.time()
        em, n_cell, passed, audit, tc = run_policy(model, batches, tgt_stoi, tgt_itos, policy)
        cache[name] = (em, n_cell)
        if name == "forced_e3":
            token_correct = tc
        table[name] = {
            "exact_match_pct": round(100 * float(em.mean()), 2),
            "calls_per_example": round(float(n_cell.mean()), 3),
            "audit_passed": bool(passed),
            "hook_counts": audit,
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{name:10s} EM {table[name]['exact_match_pct']:6.2f}  "
              f"calls/example {table[name]['calls_per_example']:7.3f}  "
              f"audit {'ok' if passed else 'FAILED'}  ({table[name]['seconds']}s)", flush=True)

    em_h, nc_h = cache["halting"]
    em_b, nc_b = cache["forced_e3"]
    ni = bootstrap.non_inferiority_test(em_h - em_b, groups, margin=MARGIN_PP / 100,
                                        n_resamples=args.resamples)
    ratio = bootstrap.call_ratio_ci(nc_h, nc_b, groups, n_resamples=args.resamples)
    seq = transitions.depth_transitions(
        np.column_stack([cache["forced_e0"][0], cache["forced_e1"][0], cache["forced_e3"][0]]))
    tok = transitions.depth_transitions(token_correct)

    def show(label, tr):
        print(label)
        for (a, b), r in tr.items():
            print(f"  e{DEPTHS[a]} -> e{DEPTHS[b]}:  repair {r[transitions.REPAIR]:.3f}  "
                  f"harm {r[transitions.HARM]:.3f}  preserve {r[transitions.PRESERVE]:.3f}  "
                  f"unresolved {r[transitions.UNRESOLVED]:.3f}  (n = {r['n']})")

    print(f"\nhalting vs forced e3 (group-cluster bootstrap, {args.resamples} resamples)")
    print(f"  dEM = {100 * ni.point:+.2f} pp   95% CI [{100 * ni.lo:+.2f}, {100 * ni.hi:+.2f}] pp")
    print(f"  verdict: {ni.verdict} (margin {MARGIN_PP:+.1f} pp)")
    print(f"  call ratio = {ratio['point']:.4f}   95% CI [{ratio['lo']:.4f}, {ratio['hi']:.4f}]")
    show("token-level transitions between forced depths", tok)
    show("sequence-level transitions between forced depths", seq)

    if args.out:
        json.dump({
            "checkpoint": str(ckpt), "n_examples": len(dev), "table": table,
            "non_inferiority": ni.as_dict(), "call_ratio": ratio,
            "transitions_token": {f"e{DEPTHS[a]}_e{DEPTHS[b]}": r for (a, b), r in tok.items()},
            "transitions_sequence": {f"e{DEPTHS[a]}_e{DEPTHS[b]}": r for (a, b), r in seq.items()},
        }, open(args.out, "w", encoding="utf-8"), indent=1)
        print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
