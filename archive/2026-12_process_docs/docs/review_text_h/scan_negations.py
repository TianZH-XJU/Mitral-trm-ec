import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "paper/acl/main.tex"
txt = open(path, encoding="utf-8").read()
txt = re.sub(r"\s+", " ", txt)
parts = re.split(r"(?<=[.;])\s+", txt)
hits = []
for s in parts:
    if re.search(r"\b(not|never|only)\b", s, re.I):
        if s.count("$") > 6:
            continue
        hits.append(s.strip()[:260])
print(len(hits), "sentences with not/never/only:")
for i, s in enumerate(hits, 1):
    print(f"[{i}] {s}")
