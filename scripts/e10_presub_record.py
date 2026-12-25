"""Append the pre-submission fix round to the promotion record."""
import json
from pathlib import Path

p = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main/archive/2026-12_process_docs/docs/review_text_h/promotion_record.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["promoted"]["main.tex"]["sha256_16"] = "e52c10b6e06710d7"
d["promoted"]["main.pdf"]["sha256_16"] = "6f7dc251c5b95e5a"
d["presubmission_audit_round"] = {
    "trigger": "user-supplied pre-submission audit of the 12-page PDF",
    "verdicts": {
        "graves_2016_attribution": "REAL - intro sentence rewritten to attribute Universal Transformers (recurrent self-attention) and Adaptive Computation Time (learned computation) separately",
        "table10_coverage_vs_4_3": "REAL - 4.3 sentence now scopes the simple baselines (GRU both splits; LSTM and Vanilla RNN test; KL exit additionally on gen for LSTM/RNN and test for Transformer) and cites the appendix table",
        "genotypes_not_stored": "FALSE premise - all 45 stage2 search files store the dim-5 genotype, best_em and eval_history; p3r1/feat_stats store normalization; p3r3 confirm files store the frozen policy vector; paper sentence corrected to state what IS stored",
        "four_examples": "VERIFIED - GA model-seed s1 opt-seed s1: 159->163/192 (+4 examples); Table 7 caption now carries 'best single run +4 examples, GA on s1'",
        "naming_256": "unified to '256-example training subset' (caption of Table 3 fixed)",
        "mamba_030_floor": "REAL - defined in Table 6 caption and 5.3 text as the 0.30 exact-match acceptance floor (source: stage2_mamba_latent.py)",
        "bootstrap_units": "4.2 sentence now names Table 9 for the example-resampled step-size transfer intervals",
        "binomial_ub_assumption": "5.1 prose and Table 11 caption now state the independent-examples binomial assumption",
        "kl_exit_split_in_intro": "intro now separates stop-rate-matched (about half) from fixed 5e-4 (up to 77%)",
        "conclusion_scopes": "two-seeds loss scoped to the 256-example subset; 4-of-9 transfers scoped to the diagnostic subset",
        "six_vs_four_metrics": "already resolved by the H-cycle wording (Table 6 = four of the six summaries; displacement quantified in text)"
    },
    "layout": "13 + 7 + 4 + 7 edits; brief p9 overflow reclaimed from approved menu categories (process dedup, preview trims); 0 errors / 0 overfull / 12 pages / conclusion ends p8 / appendix tables p12; aclpubcheck 920 (below the 927 prior and 921 original baselines, same spurious margin class)",
}
p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
print("record updated")
