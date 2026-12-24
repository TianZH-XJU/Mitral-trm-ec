# Canonical PDF staleness record (Cycle D, per user decision)

- Decision: at Cycle D D0 the user was asked whether to rebuild the canonical `paper/acl/main.pdf` from the updated `main.tex` (with pre-promotion byte snapshots). The user chose **"保持现状" (keep the canonical PDF as is)**. No promotion was performed; no file in `paper/acl/` other than `main.tex` was modified in Cycle D.
- Consequence: the canonical `paper/acl/main.pdf` (599,225 bytes, built 2026-12-24 02:31:42) **predates** both text revisions and is stale:
  1. the Cycle C application (2026-12-24 12:24): the 11 reviewed single-line corrections, including the Geiping et al. (2025) related-work distinction sentence targeted by reviewer comment 3; and
  2. the Cycle D application (2026-12-24 13:13): the first-gate call-cost clause correction at line 590 ("4--7\%" -> "3.45--6.78\% more calls").
- Current canonical source of record: `paper/acl/main.tex`, SHA-256 `28f0338ed3005ffedc809ec30d0144e34dac0bb843f6c4772a1854050fa5cc6f` (56,958 bytes), byte-identical to the D3-reviewed candidate `paper/acl/review_text_d/main.tex`.
- Verified compiled PDF of the current canonical source (12 pages, 0 errors, 0 LaTeX warnings):
  - After the Cycle C text only: `paper/acl/review_text_c_applied/main.pdf` (601,418 bytes, SHA-256 `b6d5b967e6d6219479037a5c549e7a61a6572f049d745254090c1970f1f9f0ad`).
  - After the Cycle C text plus the Cycle D clause fix (newest, supersedes the above): `paper/acl/review_text_d/main.pdf` (601,431 bytes, SHA-256 `3cdcf5861c49314689b1068f0f8d484ab69637fa8f3a0768d7b4651dc70ac1ec`), compiled in the isolated candidate directory; compile evidence in `paper/acl/review_text_d/compile_report.json`.
- How to refresh the canonical PDF later, if desired: byte-copy `paper/acl/review_text_d/{main.pdf,main.aux,main.bbl,main.blg,main.log,main.out}` into `paper/acl/` (optionally snapshotting the six pre-existing outputs first, per the Cycle D plan's promotion procedure). Nothing else is required; no compile inside `paper/acl/` itself is needed.
- This record is documentation only; it changes no build artifact.
