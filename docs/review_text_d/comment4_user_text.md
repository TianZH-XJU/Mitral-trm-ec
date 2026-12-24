# Reviewer comment 4 — original text as supplied by the user (D0 receipt)

- Received: Cycle D D0 `ask_user_question`, Q1 answer (free text).
- Supplied by: the user (paper author), pasted from the original reviewer message.
- Status: recorded verbatim below; treatment deferred to Cycle E per `docs/review_text_d_plan.md` (Cycle D scope unchanged).
- Note on the paste: the received text begins with a short duplicated leading fragment ("Hi Zihan! I went through the draft. I like the idea, especially how"), then the full message. Both are preserved below exactly as received, byte for byte; nothing is corrected, interpreted, or reordered.

## Verbatim text as received

```
Hi Zihan! I went through the draft. I like the idea, especially how

Hi Zihan! I went through the draft. I think, overall, I like the idea, especially the early halting mechanism and how you verify the actual computational savings. A few suggestions from my side:

1. First concern is that most experiments are on 256 training samples. Reviewers must raise concern about this. I'd strongly recommend evaluating on the official test and generalization sets if possible.
2. As e1 already performs quite well in Table 2, I'd like to see a direct comparison against it, along with some other simple halting baselines.
3. Make the novelty clearer compared to existing adaptive inference methods, particularly Geiping et al. (2025).
4. The evolutionary search gains seem quite small. I'd keep this as a secondary finding and focus more on early halting and latent dynamics.
5. Please double-check the zero-width confidence intervals in Table 3 and justify the non-inferiority margin.

I agree with simplifying Figure 1 as well. Given the time left, I would prioritize the experiments and baselines first. Overall, I think this has good potential for SRW!
```

## Extracted item under treatment (verbatim, unmodified)

> 4. The evolutionary search gains seem quite small. I'd keep this as a secondary finding and focus more on early halting and latent dynamics.

## Disposition

- Comment 4 is text-only (per the user's earlier categorization) and is the last of the five comments without completed treatment.
- Cycle E will handle it under the full 0–7 cycle template. No content for it is drafted, inferred, or applied in Cycle D.
- Related reviewer remarks outside comment 4's scope, for the record only: the Figure 1 simplification remark ("I agree with simplifying Figure 1 as well") is out of scope per the user's standing instruction that fig1 and all figures remain untouched.
