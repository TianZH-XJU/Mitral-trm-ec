"""Tests for the TRACER package. Run from the repository root with

    python -m unittest tests.test_tracer -v

Only ``numpy`` and ``torch`` are required.
"""
import unittest

import numpy as np
import torch

from tracer import bootstrap, halting, latent, stepscale, transitions

torch.manual_seed(0)


class ToyEncoder(torch.nn.Module):
    """Same calling convention as the repository's ``EncoderGRU``:
    token ids in, ``(outputs, last hidden state)`` out."""

    def __init__(self, emb, d):
        super().__init__()
        self.emb, self.gru = emb, torch.nn.GRU(d, d, batch_first=True)

    def forward(self, src, lengths):
        out, _ = self.gru(self.emb(src))
        # last state at the last *valid* position, so that padding the batch
        # out to a common length cannot change a row (as with packed sequences)
        return out, out[torch.arange(src.size(0)), lengths - 1]


class ToyModel(torch.nn.Module):
    """A tiny recursive decoder with the attribute layout of the
    repository's ``RecursiveSeq2Seq`` (``encoder``, ``attn``, ``dec_cell``,
    ``emb``, ``refine``, ``out``), so that the real ``GRUOps`` adapter
    applies to it unchanged."""

    def __init__(self, vocab=24, d=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.encoder = ToyEncoder(self.emb, d)
        self.dec_cell = torch.nn.GRUCell(2 * d, d)
        self.refine = torch.nn.GRUCell(3 * d, d)
        self.out = torch.nn.Linear(d, vocab)

    @staticmethod
    def attn(h_prev, enc_out, mask):
        ctx = (enc_out * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        return ctx, None


def random_sources(n=40, vocab=20, max_len=9):
    rng = np.random.default_rng(1)
    return [rng.integers(4, vocab, size=int(rng.integers(3, max_len))).tolist()
            for _ in range(n)]


class HaltingTest(unittest.TestCase):
    def setUp(self):
        self.model = ToyModel().eval()
        self.srcs = random_sources()

    def run_policy(self, policy, **kw):
        dec = halting.CausalHaltingDecoder(halting.GRUOps(self.model), policy)
        return dec.decode(self.srcs, bos=1, eos=2, **kw)

    def test_forced_e0_executes_no_refinement(self):
        run = self.run_policy(halting.ForcedPolicy(0))
        self.assertTrue(run.audit_passed)
        self.assertEqual(run.audit["refine"], 0)
        self.assertEqual(run.n_cell, run.n_generated)

    def test_audit_holds_for_every_policy(self):
        for policy in (halting.ForcedPolicy(1), halting.ForcedPolicy(3),
                       halting.ThresholdPolicy("top1", 0.85, "top1", 0.90),
                       halting.ThresholdPolicy("entropy", 0.5, "kl", 0.1)):
            run = self.run_policy(policy)
            self.assertTrue(run.audit_passed, policy)
            self.assertGreaterEqual(run.n_cell, run.n_generated)

    def test_halting_never_costs_more_calls_than_forced(self):
        forced = self.run_policy(halting.ForcedPolicy(3))
        halted = self.run_policy(halting.ThresholdPolicy())
        self.assertLessEqual(halted.n_cell, forced.n_cell)

    def test_forced_depth_reproduces_unconditional_decoding(self):
        """Tokens of forced e3 must not depend on which other rows are batched."""
        dec = halting.CausalHaltingDecoder(halting.GRUOps(self.model),
                                           halting.ForcedPolicy(3))
        whole = [r.tokens for r in dec.decode(self.srcs, 1, 2).results]
        halves = [r.tokens for i in range(0, 40, 20)
                  for r in dec.decode(self.srcs[i:i + 20], 1, 2).results]
        self.assertEqual(whole, halves)

    def test_thresholds_are_monotone_in_calls(self):
        calls = [self.run_policy(halting.ThresholdPolicy("top1", t, "top1", t)).n_cell
                 for t in (0.5, 0.9, 0.999)]
        self.assertEqual(calls, sorted(calls))

    def test_bad_signal_is_rejected(self):
        with self.assertRaises(ValueError):
            halting.ThresholdPolicy("kl", 0.5, "top1", 0.9)

    def test_forced_depth_executes_exactly_k_refinements_per_token(self):
        """forced eK: one base call and K refinement calls for every token."""
        for k in (0, 1, 3):
            run = self.run_policy(halting.ForcedPolicy(k))
            self.assertEqual(run.n_cell, (k + 1) * run.n_generated, k)
            self.assertEqual(run.audit["refine"], k * run.n_generated, k)
            self.assertEqual(sum(d * c for r in run.results
                                 for d, c in r.depth_hist.items()),
                             k * run.n_generated, k)

    def test_tokens_match_a_row_by_row_reference_decode(self):
        """The batched decoder must reproduce a plain one-row-at-a-time
        greedy decode: the carried hidden state and the fed-back token
        have to advance exactly once per generated token."""
        model, srcs = self.model, self.srcs[:6]
        dec = halting.CausalHaltingDecoder(halting.GRUOps(model), halting.ForcedPolicy(0))
        got = [r.tokens for r in dec.decode(srcs, 1, 2).results]
        ops = halting.GRUOps(model)
        with torch.no_grad():
            for i, s in enumerate(srcs):
                src = torch.tensor([s])
                enc_out, h, mask = ops.encode(src, torch.tensor([len(s)]))
                prev, ref = torch.tensor([1]), []
                for _ in range(200):
                    h, _ = ops.base_step(prev, h, enc_out, mask)
                    tok = int(ops.logits(h).argmax(-1))
                    ref.append(tok)
                    if tok == 2:
                        break
                    prev = torch.tensor([tok])
                self.assertEqual(got[i], ref, f"row {i}")


class BootstrapTest(unittest.TestCase):
    def test_identical_scores_give_degenerate_interval(self):
        res = bootstrap.non_inferiority_test(np.zeros(100), n_resamples=2000)
        self.assertEqual((res.lo, res.hi), (0.0, 0.0))
        self.assertEqual(res.verdict, bootstrap.VERDICT_NON_INFERIOR)

    def test_uniform_loss_is_worse(self):
        res = bootstrap.non_inferiority_test(np.full(100, -0.02), n_resamples=2000)
        self.assertEqual(res.verdict, bootstrap.VERDICT_WORSE)

    def test_mixed_outcome_is_inconclusive(self):
        # mean -0.012 with a wide interval that straddles zero
        diff = np.array([-0.5] * 21 + [0.5] * 20)
        res = bootstrap.non_inferiority_test(diff, n_resamples=4000)
        self.assertLess(res.lo, res.margin)
        self.assertGreater(res.hi, 0.0)
        self.assertEqual(res.verdict, bootstrap.VERDICT_INCONCLUSIVE)

    def test_groups_stay_together(self):
        """Two groups of very different size: the resampled mean must stay
        inside the range of per-group means, whatever the draw."""
        values = np.array([0.0] * 90 + [1.0] * 10)
        groups = ["a"] * 90 + ["b"] * 10
        ci = bootstrap.group_cluster_bootstrap(values, groups, n_resamples=4000)
        self.assertGreaterEqual(ci["lo"], 0.0)
        self.assertLessEqual(ci["hi"], 1.0)

    def test_plain_bootstrap_interval_covers_the_mean(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=2000)
        ci = bootstrap.group_cluster_bootstrap(x, n_resamples=4000)
        self.assertLess(ci["lo"], 0.0)
        self.assertGreater(ci["hi"], 0.0)

    def test_ratio_matches_point_estimate(self):
        a = np.full(50, 3.0)
        ci = bootstrap.call_ratio_ci(a, 2 * a)
        self.assertAlmostEqual(ci["point"], 0.5)


class TransitionTest(unittest.TestCase):
    def test_counts(self):
        c = transitions.transition_counts([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(c, {transitions.REPAIR: 1, transitions.HARM: 1,
                             transitions.PRESERVE: 1, transitions.UNRESOLVED: 1})

    def test_rates_sum_to_one(self):
        r = transitions.transition_rates([1, 0, 0, 1], [1, 1, 0, 0])
        self.assertAlmostEqual(sum(r.values()), 1.0)

    def test_depth_transitions(self):
        c = np.array([[0, 1, 1], [1, 1, 1], [0, 0, 1]])
        d = transitions.depth_transitions(c)
        self.assertAlmostEqual(d[(0, 1)][transitions.REPAIR], 1 / 3)
        self.assertAlmostEqual(d[(1, 2)][transitions.REPAIR], 1 / 3)
        self.assertNotIn(transitions.HARM, [k for k, v in d[(1, 2)].items() if v])
        np.testing.assert_allclose(transitions.accuracy_by_depth(c), [1 / 3, 2 / 3, 1.0])

    def test_prediction_change(self):
        p = np.array([[5, 5, 6], [7, 8, 8]])
        self.assertEqual(transitions.prediction_change_rate(p, 1), 0.5)
        self.assertEqual(transitions.prediction_change_rate(p, 2), 0.5)


class LatentTest(unittest.TestCase):
    def test_straight_line_trajectory(self):
        z = np.stack([np.full((5, 3), float(k)) for k in range(4)], axis=1)
        s = latent.latent_summaries(z)
        np.testing.assert_allclose(s["state_norm"][:, 3], 3.0, rtol=1e-6)
        self.assertTrue(np.all(np.isnan(s["direction_cos"][:, :2])))
        np.testing.assert_allclose(s["direction_cos"][:, 2:], 1.0, rtol=1e-6)
        np.testing.assert_allclose(s["update_norm"][:, 0], 0.0)
        np.testing.assert_allclose(s["displacement"][:, 3], 3.0, rtol=1e-6)
        self.assertAlmostEqual(latent.first_step_displacement_share(z), 1 / 3, places=6)

    def test_orthogonal_updates_have_zero_cosine(self):
        # z_k = e_0 + ... + e_{k-1}: every update is orthogonal to the previous one
        base = np.zeros((2, 4, 4))
        base[:, 1, 0] = 1.0
        base[:, 2, :2] = 1.0
        base[:, 3, :3] = 1.0
        s = latent.latent_summaries(base)
        np.testing.assert_allclose(np.nan_to_num(s["direction_cos"]), 0.0, atol=1e-6)

    def test_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            latent.latent_summaries(np.zeros((3, 4)))


class StepScaleTest(unittest.TestCase):
    def test_identity_weights_reproduce_the_unscaled_update(self):
        pol = stepscale.StepSizePolicy(stepscale.identity_weights(),
                                       stepscale.FeatureStats())
        z, z_new = torch.zeros(8), torch.ones(8)
        out, delta, a = pol.apply(z, z_new, step=0, entropy=0.5)
        self.assertAlmostEqual(a, 1.0, places=6)
        self.assertTrue(torch.allclose(out, z_new, atol=1e-6))

    def test_zero_weights_give_half_step(self):
        pol = stepscale.StepSizePolicy([0.0] * 5, stepscale.FeatureStats())
        z, z_new = torch.zeros(8), torch.ones(8)
        out, _, a = pol.apply(z, z_new, step=1, entropy=0.5)
        self.assertAlmostEqual(a, 0.5)
        self.assertTrue(torch.allclose(out, torch.full((8,), 0.5)))

    def test_first_step_has_zero_direction(self):
        d, c = stepscale.update_features(torch.zeros(4), torch.ones(4))
        self.assertAlmostEqual(d, 1.0)      # ||1_4|| / sqrt(4)
        self.assertEqual(c, 0.0)

    def test_stats_standardize(self):
        rows = [[1.0, 2.0, 3.0, 0.0], [3.0, 4.0, 5.0, 1.0]]
        st = stepscale.FeatureStats.fit(rows)
        np.testing.assert_allclose(st.standardize([[2.0, 3.0, 4.0, 0.5]]), 0.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
