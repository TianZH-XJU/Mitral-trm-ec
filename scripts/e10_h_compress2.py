"""Cycle H: remaining approved compression-menu cuts (~17 lines).
Menu items (user-approved plan section 4): RW enumeration tightening,
table-duplicated numbers in 5.2/5.4/6, intro duplication, one-place disclosures.
"""
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "paper/acl/review_text_h/main.tex"
s = TEX.read_text(encoding="utf-8")
B = "\\"

EDITS = [
# RW1: recurrent-computation enumeration (8 citations kept)
(r"Neural programmer-interpreters made a shared core call subprograms and halt \citep{reed2016programmer}; neural Turing machines paired a controller with external memory \citep{graves2014neural}; end-to-end memory networks repeated attention over hops \citep{sukhbaatar2015memory}; relational recurrent networks added attention to the recurrent state \citep{santoro2018relational}. Transformer-XL carried state across segments \citep{dai2019transformerxl}, the recurrent memory transformer added memory tokens \citep{bulatov2022recurrent}, RWKV reformulated linear attention as recurrence \citep{peng2023rwkv}, and retentive networks connect the two as equivalent views \citep{sun2023retentive}.",
 r"Program-interpreter, memory-augmented, and relational-recurrent architectures made a shared core call subprograms, store state, and attend across steps \citep{reed2016programmer,graves2014neural,sukhbaatar2015memory,santoro2018relational}; segment-level state, memory tokens, and linear-attention recurrences carry the same idea across sequence models \citep{dai2019transformerxl,bulatov2022recurrent,peng2023rwkv,sun2023retentive}."),
# RW2: iterative-refinement enumeration (5 citations kept)
(r"Deterministic non-autoregressive modeling framed each pass as denoising \citep{lee2018deterministic}, latent refinement moved the update into a low-dimensional space \citep{lee2020iterative}, MR-P stopped when refinement converged \citep{cheng2022mrp}, and recent measurements quantify redundant rewrites across passes \citep{xiao2025empirical}; structured rewrites repair span-level errors in non-autoregressive translation \citep{geng2021rewrite}. In all of these, the pass count is fixed or chosen by a trained controller.",
 r"Deterministic non-autoregressive modeling, latent refinement in a low-dimensional update space, convergence-based stopping, redundant-rewrite measurements, and structured span rewrites \citep{lee2018deterministic,lee2020iterative,cheng2022mrp,xiao2025empirical,geng2021rewrite} all fix the pass count or choose it with a trained controller."),
# RW3: trajectory-diagnostics enumeration (9 citations kept)
(r"Fixed points and state geometry describe recurrent dynamics \citep{sussillo2013blackbox,vyas2020population}, state velocity measures per-step movement \citep{haviv2019memory}, and dynamical similarity cautions that equivalent computations need not share a geometry \citep{ostrow2023dsa}; per-unit analyses show why LSTM cell and hidden states must be read apart \citep{karpathy2015rnn,horoi2020geometry}. These observations motivate within-model summaries and rule out ranking architectures by absolute state norm, whose scale also differs in state-space models \citep{gu2022s4,gu2023mamba}.",
 r"Fixed points and state geometry describe recurrent dynamics \citep{sussillo2013blackbox,vyas2020population}, state velocity measures per-step movement \citep{haviv2019memory}, and dynamical similarity cautions that equivalent computations need not share a geometry \citep{ostrow2023dsa,kriegeskorte2008rsa,kornblith2019cka}; per-unit analyses show why LSTM cell and hidden states must be read apart \citep{karpathy2015rnn,horoi2020geometry}. These observations motivate within-model summaries and rule out ranking architectures by absolute state norm, whose scale also differs in state-space models \citep{gu2022s4,gu2023mamba}."),
# S1a: drop audit clause (stated in Sec 3)
(r"this gate reads only the confidence of the step already executed, so it intercepts before the next refinement is paid, and the audit counts what actually ran.",
 r"this gate reads only the confidence of the step already executed, so it intercepts before the next refinement is paid."),
# S1b: drop meta wrap-up sentence
(r" the traces reveal two distinct state regimes. We report both the empirical gains and the boundary conditions of these findings.",
 r" the traces reveal two distinct state regimes."),
# S1c: drop similarity clause (citations relocated to Sec 2 by RW3)
(r"Trajectory diagnostics---fixed points, update directions, state velocity---are the standard vocabulary for recurrent dynamics \citep{sussillo2013blackbox,vyas2020population,haviv2019memory}, and similarity analysis warns that absolute coordinates from different systems are not directly comparable \citep{kriegeskorte2008rsa,kornblith2019cka}. We therefore record",
 r"Trajectory diagnostics---fixed points, update directions, state velocity---are the standard vocabulary for recurrent dynamics \citep{sussillo2013blackbox,vyas2020population,haviv2019memory}. We therefore record"),
# S5.2a: span sentence dedup (numbers live in Table 3)
(r"Verdicts follow the pre-defined non-inferiority bound rather than point estimates: across the three Transformer seeds, outcomes span $-4.69$pp to $+5.47$pp, showing high sensitivity to initialization.",
 r"Verdicts follow the pre-defined non-inferiority bound rather than point estimates, and initialization matters: the three Transformer seeds span $10$pp."),
# S5.2b: wall-clock protocol note, positive framing
(r"A per-sample Transformer executor gives 0.297 under a different protocol and is never combined with these ratios.",
 r"A per-sample Transformer executor gives 0.297 under a separate protocol."),
# S5.3a: internal dedup
(r"These are within-model descriptors, not cross-architecture rankings: absolute norms are not comparable across models,",
 r"These are within-model descriptors: absolute norms are not comparable across models,"),
# C1: conclusion TFM sentence, drop trailing duplicate clause
(r"while the two seeds whose accuracy still climbs after $e_1$ lose $0.7$--$2.6$pp on both splits---the same depth-curve split the training subset showed.",
 r"while the two seeds whose accuracy still climbs lose $0.7$--$2.6$pp on both splits."),
# C2: conclusion latent para dedup (full statement in 5.3)
(r"Latent trajectories characterize the split. Bounded gated states shrink their updates after the first refinement; unbounded states keep accumulating along a consistent direction. The saturation pattern is characteristic of the bounded gated regime rather than a universal property of recursion, and absolute state norms should not be read as a ranking.",
 r"Latent trajectories characterize the split: bounded gated states shrink their updates after the first refinement, while unbounded accumulators keep changing along a consistent direction (Section~\ref{sec:res-latent})."),
]

applied = 0
for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        print(f"SKIP (count={n}): {old[:70]}")
        continue
    s = s.replace(old, new)
    applied += 1
TEX.write_text(s, encoding="utf-8", newline="\n")
print(f"applied {applied}/{len(EDITS)} edits")
