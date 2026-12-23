# Released checkpoints

Frozen recursive GRU checkpoints of the paper (COGS, multi-depth supervision
with weights 0.1 / 0.2 / 0.3 / 0.4, embedding 64, hidden 128, three
refinements, 560K parameters each). They are the "GRU" rows of the paper.

| file | contents |
| --- | --- |
| `R2_s0.pt`, `R2_s1.pt`, `R2_s2.pt` | `state_dict` of `src/model_recursive.py::RecursiveSeq2Seq`, seeds 0, 1, 2 |
| `vocab.json` | `src_itos` and `tgt_itos`; special ids are pad 0, bos 1, eos 2, unk 3 |

Load a checkpoint:

```python
import json, torch
from model_recursive import RecursiveSeq2Seq      # put src/ on sys.path first

v = json.load(open("checkpoints/vocab.json"))
model = RecursiveSeq2Seq(len(v["src_itos"]), len(v["tgt_itos"]), 64, 128, max_extra=3)
model.load_state_dict(torch.load("checkpoints/R2_s0.pt", map_location="cpu"))
model.eval()
```

Evaluate one with the halting decoder and its call audit:

```
python reproduce/halting_eval.py --seed 0 --n 3000
```

The checkpoints of the other architectures (Vanilla RNN, LSTM, Transformer,
Mamba probe) and the per-run search outputs remain in `runs/` in the layout
the experiment scripts write.
