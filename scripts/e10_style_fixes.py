"""Apply the h3-style-review fixes to the candidate main.tex (v3)."""
from pathlib import Path

bs = chr(92)
CAND = (Path(__file__).resolve().parents[1] / "paper" / "acl" /
        "review_text_h" / "main.tex")
s = CAND.read_text(encoding="utf-8")

fixes = [
    ("$3 = three stop-rate-matched repeats. A KL exit scores",
     "$3 = three stop-rate-matched repeats. NI$_{-0.5}$ per seed in "
     "$s_0s_1s_2$ order: $" + bs + "checkmark$ non-inferior, $" + bs
     + "times$ worse, $" + bs + "?$ no stored verdict. A KL exit scores"),

    ("upper bound on the discordant rate.}",
     "upper bound on the discordant rate. ni $=$ non-inferior, "
     "worse $=$ significantly worse, inc $=$ inconclusive.}"),

    ("calibrated on training examples only. NI$_{m}$ is the verdict",
     "calibrated on training examples only; Calls is the call count as "
     + bs + "% of forced $e_3$. NI$_{m}$ is the verdict"),

    ("after every threshold was frozen (Section~" + bs
     + "ref{sec:res-halt}); they were not used",
     "after every threshold was frozen; they were not used"),

    ("the KL exit (Geiping et al., 2025-style successive-step rule)",
     "the KL exit (the successive-step rule of " + bs
     + "citealt{geiping2025recurrent})"),

    (" on test; $0.17$--$0.47$" + bs + "%$ on generalization, against "
     "$e_0$'s $0.00$--$0.08$" + bs + "%$); the margin",
     " on test); the margin"),

    ("at 29--36" + bs + "%, with the same Vanilla RNN seed failing on "
     "test; on the Transformer, the seed",
     "at 29--36" + bs + "% (Table~" + bs + "ref{tab:crossarch}), with "
     "the same Vanilla RNN seed failing on test. On the Transformer, "
     "the seed"),

    ("of a 256-example training subset while executing",
     "of a 256-example training subset (the six zero-discordant cases "
     "bound the discordant rate at 1.16" + bs + "%, one-sided 95" + bs
     + "%) while executing"),
]

for old, new in fixes:
    c = s.count(old)
    assert c == 1, (old[:70], c)
    s = s.replace(old, new)

CAND.write_text(s, encoding="utf-8", newline="\n")
print("all 8 fixes applied")
