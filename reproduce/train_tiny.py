"""Train a recursive GRU on a subset of COGS.

This is a *minimal* reproduction of the model family used in the paper, not
a re-run of the paper's training recipe (24,155 examples, 15 epochs, four
architectures). It produces a checkpoint that ``halting_eval.py`` and the
``tracer`` package can be used on without any other dependency.

    python reproduce/train_tiny.py                      # 8,000 examples, 8 epochs (about 16 minutes on CPU)
    python reproduce/train_tiny.py --n_train 24155 --epochs 15   # the paper's recipe for the GRU
    python reproduce/train_tiny.py --n_train 1500 --epochs 2      # smoke test only; the model does not learn to stop

Output: reproduce/output/ckpt.pt and reproduce/output/vocab.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data_cogs import load_cogs  # noqa: E402
from data_scan import BOS, EOS, PAD, build_vocab, collate, to_ids  # noqa: E402
from model_recursive import RecursiveSeq2Seq  # noqa: E402

SUPERVISION_WEIGHTS = (0.1, 0.2, 0.3, 0.4)   # multi-depth supervision of the paper


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", default=str(ROOT / "data" / "cogs" / "train.tsv"))
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "reproduce" / "output"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    all_pairs = load_cogs(args.train)
    pairs = random.sample(all_pairs, args.n_train) if args.n_train < len(all_pairs) else all_pairs
    # The vocabulary always comes from the whole training split (as in the
    # paper); training on a subset then still covers the development vocabulary.
    src_itos, src_stoi = build_vocab(all_pairs, 0)
    tgt_itos, tgt_stoi = build_vocab(all_pairs, 1)
    items = [(to_ids(s, src_stoi), to_ids(t, tgt_stoi)) for s, t, _ in pairs]

    model = RecursiveSeq2Seq(len(src_itos), len(tgt_itos), emb=64, hid=128, max_extra=3)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{len(pairs)} examples | src vocab {len(src_itos)} | tgt vocab {len(tgt_itos)} "
          f"| {sum(p.numel() for p in model.parameters())} parameters")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n_batches = 0.0, 0
        for i in range(0, len(items), args.batch):
            src, slen, tgt_in, tgt_out = collate(items[i:i + args.batch])
            logits, _ = model.forward_depths(src, slen, tgt_in)
            loss = sum(w * F.cross_entropy(l.reshape(-1, l.size(-1)), tgt_out.reshape(-1),
                                           ignore_index=PAD)
                       for w, l in zip(SUPERVISION_WEIGHTS, logits))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            n_batches += 1
        print(f"epoch {epoch}/{args.epochs}  loss {total / n_batches:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "ckpt.pt")
    json.dump({"src_itos": src_itos, "tgt_itos": tgt_itos,
               "recipe": {"n_train": len(pairs), "epochs": args.epochs,
                          "batch": args.batch, "lr": args.lr, "seed": args.seed}},
              open(out / "vocab.json", "w"))
    print(f"saved {out / 'ckpt.pt'} and {out / 'vocab.json'}")


if __name__ == "__main__":
    main()
