# Geiping et al. (2025) venue verification (Cycle D, priority 3, record-only)

## Question

Does `paper/acl/references.bib` lines 601–609, entry `geiping2025recurrent`, correctly state the publication venue?

The entry says:

```
@inproceedings{geiping2025recurrent,
  title = {Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach},
  author = {Geiping, Jonas and McLeish, Sean and Jain, Neel and Kirchenbauer, John and Singh, Siddharth and Bartoldson, Brian R. and Kailkhura, Bhavya and Bhatele, Abhinav and Goldstein, Tom},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2025},
  eprint = {2502.05171},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2502.05171}
}
```

Prior state of doubt: `docs/review_text_c/geiping_reading_record.json` records `venue_evidence_in_pdf=false` — the arXiv v2 PDF itself (the copy read in Cycle C, `docs/review_text_c/geiping_2502.05171v2.pdf`) does not state an acceptance venue, so the bib's booktitle could not be confirmed from the PDF alone.

## Verification method (per docs/review_text_d_plan.md, priority 3) and results

1. arXiv abs page (https://arxiv.org/abs/2502.05171): the Comments field mentions the released model and code/data recipe URLs; it does not assert a venue. Inconclusive on its own, as expected.
2. Official NeurIPS 2025 proceedings, proceedings.neurips.cc: the paper is listed in the NeurIPS 2025 proceedings as a Main Conference paper:
   - Abstract page: https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html
   - Paper PDF: https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf
   - Title matches exactly: "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach".
   - Author list matches the bib entry exactly (order and spelling): Geiping, McLeish, Jain, Kirchenbauer, Singh, Bartoldson, Kailkhura, Bhatele, Goldstein.
3. Corroborating official listings:
   - NeurIPS 2025 virtual site poster: https://neurips.cc/virtual/2025/poster/117966
   - OpenReview forum: https://openreview.net/forum?id=S3GhJooWIC

Verification was performed via web search of these public pages (search snippets and result URLs); no repository file was changed.

## Outcome

- **The booktitle "Advances in Neural Information Processing Systems" with year 2025 is CORRECT**: the paper is published in the NeurIPS 2025 proceedings (main conference). The title and the nine author names in the bib entry match the official proceedings listing exactly.
- Per the plan's edit policy, **no BibTeX edit is required or made**: the entry already states this venue. `references.bib` remains SHA-256 `aa8b6c528cf2c268d1c49c0e66ecaa09d2210e70acc3918500ac73865fdfc8a7` (recheck at Cycle D close should confirm).
- The Cycle C/C5 doubt ("venue not established by the arXiv v2 PDF") is now resolved by external evidence: the PDF simply does not print the venue, but the venue is independently confirmed.

## Residual note (non-blocking)

The entry cites the arXiv URL/eprint alongside the booktitle. Whether to switch the `url` field to the proceedings page (or add a `pages`/`note` field) is a style choice, not a correctness issue; ACL style typically allows either. No change made.
