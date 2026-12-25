"""Scrub the GitHub username from mirror-visible files (anonymity for review).
Reversible: git history keeps the originals; restore after acceptance.
"""
from pathlib import Path

ROOT = Path("C:/Users/32085/Desktop/Mitral-trm-ec-main")

def scrub(rel, pairs):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    changed = 0
    for old, new in pairs:
        if old in s:
            s = s.replace(old, new)
            changed += 1
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"{rel}: {changed}/{len(pairs)} replacements")

scrub("CITATION.cff", [
    ('  - alias: "TianZH-XJU"', '  - alias: "the TRACER authors"'),
    ('value: "https://github.com/TianZH-XJU/Mitral-trm-ec"',
     'value: "https://anonymous.4open.science/r/NAACL-SRW"  # TODO(post-acceptance): restore the public repository URL'),
    ('repository-code: "https://github.com/TianZH-XJU/Mitral-trm-ec"',
     'repository-code: "https://anonymous.4open.science/r/NAACL-SRW"  # TODO(post-acceptance): restore'),
])
scrub("ACKNOWLEDGMENTS.md", [
    ("`TianZH-XJU` maintains the repository", "The TRACER authors maintain the repository"),
])
scrub("LICENSE", [
    ("Copyright 2026 TianZH-XJU and the Mitral-trm-ec contributors",
     "Copyright 2026 the TRACER authors and contributors"),
])
scrub("README.md", [
    ("author = {TianZH-XJU},", "author = {{The TRACER authors}},"),
    ("TianZH-XJU and the Mitral-trm-ec contributors. You may use, modify and",
     "The TRACER authors and contributors. You may use, modify and"),
])
print("done")
