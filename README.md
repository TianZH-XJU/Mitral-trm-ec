# TRACER

**Token-level analysis and control for recursive sequence models.**

Recursive models reapply a shared refinement cell to improve a prediction.
TRACER measures what each refinement step actually does, halts refinement
for tokens that no longer need it, audits that the skipped computation
really does not run, and searches a step-size policy for the latent update.
All experiments use the COGS semantic-parsing benchmark with frozen checkpoints.

This repository contains the plug-and-play `tracer` package, a minimal
reproduction, the full experiment pipeline behind the paper, and the paper
sources.

---

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [The `tracer` package](#the-tracer-package)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [The paper](#the-paper)
- [Experiment pipeline](#experiment-pipeline)
- [Third-party components](#third-party-components)
- [Citation](#citation)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## Installation

Python 3.10 to 3.12. Everything runs on CPU; a GPU build of PyTorch also works.

**One command** (uses conda when it is available, otherwise a local virtual
environment):

```bash
bash setup_env.sh          # Linux, macOS, Git Bash on Windows
setup_env.bat              # Windows command prompt
```

The script creates the environment from `environment.yml` (conda) or
`environment.txt` (pip), installs the `tracer` package in editable mode and
runs the test suite.

**By hand:**

```bash
conda env create -f environment.yml && conda activate tracer   # or:
pip install -r environment.txt                                 # (any name works for pip)
pip install -e .
python -m unittest tests.test_tracer        # 25 tests, about 3 seconds
```

Only the `tracer` package itself is needed for [Quick start](#quick-start);
`pycma` is only used by the search scripts of the full pipeline.

---

## Quick start

### 1. Use the released checkpoint

```bash
python reproduce/halting_eval.py --seed 0            # 500 COGS dev examples, about one minute
python reproduce/halting_eval.py --seed 0 --n 3000   # the whole dev set
```

Output of the second command on the released GRU seed 0:

```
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

This is the seed-0 row of the paper's dev-set confirmation table:
threshold halting keeps exact match within 0.1 pp while executing 25.7 % of
the calls of forced depth 3, and the forward hooks confirm that the skipped
refinements never ran.

### 2. Use the package on your own model

```python
import torch
from tracer import halting, bootstrap

class MyOps:                                   # four row-independent operations
    base_module = model.dec_cell               # cells to audit with forward hooks
    refine_module = model.refine
    def encode(self, src, lengths): ...        # -> enc_out, h0, mask
    def base_step(self, prev, h_prev, enc_out, mask): ...   # -> z0, ctx
    def refine(self, prev, ctx, z): ...        # -> z_next
    def logits(self, z): ...                   # -> logits

policy = halting.ThresholdPolicy("top1", 0.85, "top1", 0.90)
decoder = halting.CausalHaltingDecoder(MyOps(), policy, max_extra=3)
run = decoder.decode(src_ids, bos=1, eos=2, pad=0)

run.audit_passed        # True: hook-counted calls equal the logical call count
run.n_cell              # executed base + refinement calls
run.audit               # {"base": ..., "refine": ...}
run.results[0].tokens   # generated token ids

verdict = bootstrap.non_inferiority_test(em_halting - em_baseline, groups)
```

For the recursive GRU of this repository the adapter already exists:
`halting.GRUOps(model)`.

### 3. Train a model yourself

```bash
python reproduce/train_tiny.py                              # 8,000 examples, about 16 minutes on CPU
python reproduce/halting_eval.py --ckpt reproduce/output/ckpt.pt \
                                 --vocab reproduce/output/vocab.json
```

The small model reaches a much lower exact match than the released
checkpoints but reproduces the pattern of the paper: most of the gain comes
from the first refinement, and halting keeps exact match at a third of the
calls. See [reproduce/README.md](reproduce/README.md).

---

## The `tracer` package

`tracer` has no dependency on the rest of this repository (`numpy` and
`torch` only). Every function is explained in its docstring.

| Module | What it provides |
| --- | --- |
| `tracer.halting` | `ThresholdPolicy` and `ForcedPolicy`; `CausalHaltingDecoder`, which runs the base step and each refinement only for the rows that still need it; `CallAudit`, a context manager that counts the rows each cell receives through forward pre-hooks; `GRUOps`, the adapter for this repository's recursive GRU |
| `tracer.bootstrap` | `group_cluster_bootstrap` (whole groups are resampled, not single examples); `non_inferiority_test`, returning `non-inferior`, `worse` or `inconclusive` from the lower bound of a 95 % interval; `call_ratio_ci` |
| `tracer.transitions` | repair / harm / preserve / unresolved counts and rates between adjacent depths, accuracy by depth, prediction-change rate |
| `tracer.latent` | state norm, update norm, relative update, direction cosine and displacement of a latent trajectory, plus the share of the displacement covered by the first step |
| `tracer.stepscale` | `StepSizePolicy`, the five-coefficient step-size policy `z + alpha * delta z` with frozen feature statistics; `identity_weights` recovers the unmodified update |
| `tracer.data` | COGS loading and tokenization, vocabulary building, exact match, `VerbSkeletonGrouper` (the bootstrap cluster keys of the paper, derived from the training split only) |

Run `python -m unittest tests.test_tracer -v` for executable examples of
each.

---

## Reproducing the paper

Two levels are provided; see [reproduce/README.md](reproduce/README.md).

1. **Minimal reproduction** (`reproduce/`, about one minute): evaluate the
   released GRU checkpoints with the `tracer` package. On the full COGS dev
   set this reproduces the GRU rows of the paper's dev-set table (exact
   match, executed calls, call ratio and the non-inferiority verdict).
2. **Full pipeline** (`scripts/`, hours to days on CPU): the scripts that
   trained the models and wrote every result file. Their outputs are kept in
   `runs/` and `results/`, and `docs/EXPERIMENT_MAP.md` lists which script
   produced which file. Scripts are run from the repository root, for example
   `python scripts/stage2_gru_eval.py`.

Reproduced and checked for this release (seeds 0 and 1 on all 3,000 dev
examples; seed 2 gives the same executed calls, but the paper reports that
seed against forced depth 1 as its baseline):

| GRU seed | forced e3 EM | halting EM | ΔEM | 95 % CI | call ratio |
| --- | --- | --- | --- | --- | --- |
| 0 | 95.53 | 95.43 | −0.10 pp | [−0.23, 0.00] | 0.2572 |
| 1 | 97.13 | 97.07 | −0.07 pp | [−0.17, 0.00] | 0.2573 |

Bootstrap intervals are Monte Carlo estimates; the last digits can differ
between runs.

---

## Repository layout

```
Mitral-trm-ec/
├── tracer/                 plug-and-play package (halting + call audit, bootstrap, transitions, latent, step size)
├── tests/                  unit tests for tracer
├── reproduce/              minimal reproduction: train a small model, evaluate halting, audit calls
├── checkpoints/            released frozen GRU checkpoints (R2_s0..2.pt) and their vocabulary
├── src/                    models and training code used by the experiment scripts
│   ├── model_recursive.py    recursive seq2seq (shared refinement cell, multi-depth supervision)
│   ├── model_seq2seq.py      GRU seq2seq encoder/decoder with Bahdanau attention
│   ├── trajectories.py       teacher-forced trajectory recording and transition statistics
│   ├── train.py              training loop and exact-match evaluation
│   └── data_scan.py, data_cogs.py   SCAN and COGS loaders, vocabularies, batching
├── scripts/                full experiment pipeline (one script per experiment; see docs/EXPERIMENT_MAP.md)
├── configs/                frozen data manifests and splits (SHA-256 of the data, group splits)
├── data/                   COGS (train/dev TSV) and raw dataset downloads
├── runs/                   per-run outputs of the experiments (metrics, per-sample files, other checkpoints)
├── results/                summary tables and figures of the SCAN stage
├── logs/                   console logs of the experiment runs
├── docs/                   protocols, preregistrations, the experiment map and the unseal checklist
├── paper/                  the paper
│   ├── acl/                  LaTeX source, bibliography, figures and compiled PDF (English)
│   │   └── zh/                 Chinese version
│   ├── main.tex              top-level wrapper of the paper source
│   └── legacy_v0/            the first manuscript and its original backup (superseded)
├── archive/                superseded working documents (process reports, review-cycle plans, build workspaces; nothing deleted — see archive/README.md)
├── reference/              third-party code and datasets kept for reference (see below)
├── SCAN/                   SCAN dataset used by the early baselines
├── environment.yml         conda specification of the environment
├── environment.txt         the same dependencies for pip (`pip install -r environment.txt`)
├── requirements.txt        alias of environment.txt for tools that look for this name
├── setup_env.sh / .bat     one-shot environment setup
├── pyproject.toml          packaging of the tracer package
├── CITATION.cff            citation metadata
├── ACKNOWLEDGMENTS.md
└── LICENSE                 Apache License 2.0
```

The scripts expect this layout and are run from the repository root.

---

## The paper

| Path | Contents |
| --- | --- |
| `paper/acl/main.tex`, `main.pdf` | the paper (ACL style, anonymous review mode) |
| `paper/acl/references.bib` | bibliography |
| `paper/acl/figures/` | result figures |
| `paper/acl/zh/` | Chinese version (`scripts/_build_zh.py` regenerates it from the English source) |
| `paper/acl/COMPILE.md` | how to compile |
| `paper/legacy_v0/` | the first manuscript, kept for the record; its consistency audit (`scripts/manuscript_consistency_audit.py`) still refers to it |

Compile the paper:

```bash
cd paper/acl
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Experiment pipeline

The work went through three stages; `docs/EXPERIMENT_MAP.md` maps every
script to its outputs and to the table or figure of the paper.

1. **SCAN baselines** (`data.py`, `model.py`, `evaluate.py`, `train_baselines.py`
   at the root, outputs in `results/`): early latent-refinement baselines on
   the SCAN compositional-generalization benchmark.
2. **Causal halting on COGS** (`scripts/train_gate_base.py`,
   `scripts/p1*` to `p2r*`): train the recursive GRU, record token-level
   trajectories, label repair / harm transitions, and search causal
   thresholds.
3. **Cross-architecture study** (`scripts/stage2_*`, `scripts/e1_*` to
   `e7_*`): Vanilla RNN, LSTM, Transformer and a Mamba probe; latent
   trajectories; the executed-call audit and wall-clock measurements; the
   step-size search and its transfer; the dev-set confirmation.

Audit scripts that cross-check the numbers (`scripts/wrapup_consistency_audit.py`,
`scripts/manuscript_consistency_audit.py`) are kept next to the experiments
they check.

---

## Third-party components

`reference/` and `SCAN/` hold third-party code and datasets that were cloned
or downloaded for the experiments (among others the COGS and SCAN datasets,
OpenNMT-py, pycma and the TaH repository). They keep the licenses their
authors gave them and are **not** covered by this repository's Apache
License; check each directory before redistributing or reusing them. Data
files in `data/` are likewise subject to the terms of the original datasets.

---

## Citation

The paper is under double-blind review. Until it is published, cite the
repository:

```bibtex
@misc{tracer2026,
  title  = {TRACER: Token-level Recursive Analysis, Control, and Evolutionary
            Refinement for Sequence Models},
  author = {{The TRACER authors}},
  year   = {2026},
  howpublished = {\url{https://anonymous.4open.science/r/NAACL-SRW}},  % TODO(post-acceptance): restore the repository URL
  license = {Apache-2.0}
}
```

`CITATION.cff` carries the same metadata and will be updated with the paper
reference on publication.

---

## License

Apache License, Version 2.0 (see [LICENSE](LICENSE)); copyright 2026
The TRACER authors and contributors. You may use, modify and
redistribute the code, including commercially, provided that you keep the
license and copyright notice and state your changes. The license includes a
patent grant.

---

## Acknowledgments

See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).
