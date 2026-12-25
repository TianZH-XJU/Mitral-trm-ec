"""Reclaim ~11 lines from approved menu categories (process duplication,
results previews in intro/related-work) to restore the 8-page limit."""
from pathlib import Path

P = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main/paper/acl/main.tex")
s = P.read_text(encoding="utf-8")
B = chr(92)

EDITS = [
# (a) 3 step-size: drop the outer-fold protocol half (stated in 4.3 + 5.4)
(r"For each model seed, the search freezes one selected inner-fold policy with its feature-normalization statistics and evaluates it on a 640-sample outer fold; separately, the GA policy frozen from GRU seed 0 is applied unchanged to Vanilla RNN, LSTM, and Transformer.",
 r"Separately, the GA policy frozen from GRU seed 0 is applied unchanged to Vanilla RNN, LSTM, and Transformer."),
# (b) 2 dynamic-depth: drop the punchline duplicated by S3's audit paragraph
(r" Savings are real only if the decoder actually omits the gated refinement, which calls for counting executed calls rather than inferring depth.",
 ""),
# (c) 4.3: audit clause dedup (full statement in S3)
(r"the executor with forward hooks verifies that skipped refinements trigger no calls, and forced-$e_0$/forced-$e_1$/forced-$e_3$ controls rule out accounting artifacts.",
 r"forced-$e_0$/forced-$e_1$/forced-$e_3$ controls rule out accounting artifacts, and the executed-call audit of Section~\ref{sec:method} applies throughout."),
# (e) 1 para 2: drop the results preview (S5.3's findings)
(r"We therefore record the latent state at every depth for four architectures and compare its norm, displacement, direction, and prediction change. Bounded-state models change most in the first refinement and then shrink their updates; the Transformer's updates stay nearly collinear while its state norm grows steadily. This contrast raises a second question:",
 r"We therefore record the latent state at every depth for four architectures and compare its norm, displacement, direction, and prediction change. This raises a second question:"),
# (h) 4.3: reporting-convention second half (one-place rule)
(r"Seeds that meet neither non-inferiority nor a significant loss are reported as inconclusive, and negative cases are reported alongside positive ones.",
 r"Seeds that meet neither non-inferiority nor a significant loss are reported as inconclusive."),
# (l) 2 trajectory: trim the question restatement (S5.4's job)
(r"Our search adjusts only the step size of an executed refinement, at matched budget, and asks whether the gain survives held-out data and another architecture.",
 r"Our search adjusts only the step size of an executed refinement, at matched budget."),
# (n) 1 para 3: trim the revealing-clause (S5.3's finding)
(r"Its second component reduces each latent trajectory to a norm, a displacement, and an update direction, revealing where first-step gains saturate and where they do not.",
 r"Its second component reduces each latent trajectory to a norm, a displacement, and an update direction."),
]

applied = 0
for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        print(f"SKIP (count={n}): {old[:70]}")
        continue
    s = s.replace(old, new)
    applied += 1
P.write_text(s, encoding="utf-8", newline="\n")
print(f"applied {applied}/{len(EDITS)}")
