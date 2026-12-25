"""Fix the promotion record hashes after the framework-figure move."""
import json
from pathlib import Path

p = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main/docs/review_text_h/promotion_record.json")
d = json.loads(p.read_text(encoding="utf-8"))
d["promoted"]["main.tex"]["sha256_16"] = "646fa29690cb66f7"
d["promoted"]["main.pdf"]["sha256_16"] = "826a882634b9e858"
d["framework_figure_v2"]["note"] = (
    "63 changed lines in tikz body; wrapper/caption/label identical; "
    "then moved earlier in source (scripts/e10_move_framework_fig.py) per user request "
    "so it floats to page 4 (the architecture-discussion page) instead of page 5; "
    "build 0 errors 0 overfull; 12 pages; conclusion ends p8; appendix p12; "
    "aclpubcheck 927 unchanged"
)
p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
print("record fixed")
