# Minimal reproduction

Everything here runs on CPU with the `tracer` package and needs no other part
of the experiment pipeline.

| File | Purpose |
| --- | --- |
| `halting_eval.py` | Decode the COGS dev set under forced depths 0, 1, 3 and threshold halting; count executed calls with forward hooks; test halting for non-inferiority; report depth transitions |
| `train_tiny.py` | Train a recursive GRU from scratch on a subset of COGS, for a reproduction that does not rely on the released checkpoints |

Run both from the repository root. Outputs go to `reproduce/output/` (and
`reproduce/output_<name>/`), which is not tracked by git.

## 1. Released checkpoints (about one minute)

```bash
python reproduce/halting_eval.py --seed 0 --n 3000
python reproduce/halting_eval.py --seed 1 --n 3000
python reproduce/halting_eval.py --seed 2 --n 3000 --out reproduce/results/seed2.json
```

Measured on all 3,000 dev examples:

```
$ python reproduce/halting_eval.py --seed 0 --n 3000
3000 dev examples in 1733 groups
forced_e0  EM  91.90  calls/example  45.255  audit ok
forced_e1  EM  95.13  calls/example  90.258  audit ok
forced_e3  EM  95.53  calls/example 180.480  audit ok
halting    EM  95.43  calls/example  46.411  audit ok

halting vs forced e3 (group-cluster bootstrap, 5000 resamples)
  dEM = -0.10 pp   95% CI [-0.23, +0.00] pp
  verdict: non-inferior (margin -0.5 pp)
  call ratio = 0.2572   95% CI [0.2565, 0.2579]
```

Agreement with the paper's dev-set confirmation table:

| GRU seed | forced e3 EM | halting EM | ΔEM | 95 % CI | call ratio |
| --- | --- | --- | --- | --- | --- |
| 0, this script | 95.53 | 95.43 | −0.10 pp | [−0.23, 0.00] | 0.2572 |
| 0, paper | 95.53 | 95.43 | −0.10 pp | [−0.23, 0.00] | 0.2572 |
| 1, this script | 97.13 | 97.07 | −0.07 pp | [−0.17, 0.00] | 0.2573 |
| 1, paper | 97.13 | 97.07 | −0.07 pp | [−0.17, 0.00] | 0.2573 |

Bootstrap intervals are Monte Carlo estimates, so their last digits can
change between runs.

**Seed 2 is not directly comparable.** The paper reports seed 2 against
forced depth 1 as its baseline (ratio 0.5182), because that is its best fixed
depth; this script always compares against forced depth 3 and obtains
+0.03 pp, 95 % CI [−0.07, +0.16], ratio 0.2589. The raw call counts agree
with the paper's data audit: 47.077 calls per example under halting and
90.845 under forced depth 1.

`audit ok` means the forward hooks counted exactly one base call per
generated token and one refinement call per executed refinement, so the
saved calls were really not computed.

## 2. Train a model from scratch (about 16 minutes on CPU)

```bash
python reproduce/train_tiny.py
python reproduce/halting_eval.py --ckpt reproduce/output/ckpt.pt --vocab reproduce/output/vocab.json
```

`train_tiny.py` uses the paper's recipe (embedding 64, hidden 128, three
refinements, multi-depth supervision 0.1 / 0.2 / 0.3 / 0.4, Adam 1e-3, batch
32, gradient clipping 1.0) on a random subset of the training split; the
vocabulary is always built from the whole training split. With the default
8,000 examples and 8 epochs, evaluated on 500 dev examples:

```
forced_e0  EM  29.20  calls/example  48.796  audit ok
forced_e1  EM  79.00  calls/example  92.668  audit ok
forced_e3  EM  79.60  calls/example 185.784  audit ok
halting    EM  79.60  calls/example  62.044  audit ok

call ratio = 0.3340   95% CI [0.3274, 0.3409]
```

The model is far below the paper's (91.9 % at depth 0, 95.5 % at depth 3),
but it shows the same pattern: most of the gain comes from the first
refinement, the second and third add little, and halting keeps exact match
at a third of the calls. Smaller settings are not useful: with 1,500
examples and 2 epochs the model does not learn to stop, and exact match
stays at zero. The paper's own recipe for the GRU is
`--n_train 24155 --epochs 15`.

## 3. Options

| Option | Meaning |
| --- | --- |
| `--seed 0\|1\|2` | released GRU checkpoint |
| `--ckpt`, `--vocab` | own checkpoint and vocabulary |
| `--n` | number of dev examples (0 = all); a fixed random sample when smaller than 3,000 |
| `--tau0`, `--tau1` | gate thresholds (paper: 0.85 and 0.90) |
| `--resamples` | bootstrap resamples (default 5,000) |
| `--out` | write the results to a JSON file |

## 4. Full pipeline

The scripts that produced every result of the paper are in `scripts/`;
`docs/EXPERIMENT_MAP.md` lists them with their outputs.
