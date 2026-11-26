"""Check CausalPC against an independent rewrite of docs/causal_pc_math.md.

The rewrite below does not use CausalPC, SynapticEligibility or IFNeuron, so a
mistake in one is unlikely to be repeated in the other. check.npz is generated
by the reference code itself; these tests make sure it still says what the
notes say.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from causal_pc import CausalPC, SynapticEligibility
from surrogate_pc import threshold_slope

ALPHA = 1 - math.exp(-0.5)
STEPS = 32
CHECK = Path(__file__).parent / "artifacts" / "contest" / "check.npz"


def slope(u):
    """Surrogate dspike/du at the pre-reset voltage u (threshold 1)."""
    return 0.5 / (1 + np.abs(u - 1.0) / 0.5) ** 2


def fire(v, charge):
    """IF step: add charge, spike at u >= 1, subtract 1 on a spike."""
    u = v + charge
    s = (u >= 1.0).astype(float)
    return u, s, u - s


def notes_gradients(W, b, x, target, gain=8.0):
    """One training batch written straight from the notes (sections 1-5)."""
    n, hidden, out = len(x), W[0].shape[1], W[1].shape[1]
    v_in, v_pred, v_rep, v_out = (np.zeros((n, k)) for k in (x.shape[1], hidden, hidden, out))
    e_h, e_y, f = np.zeros((n, hidden)), np.zeros((n, out)), np.zeros((n, hidden))
    # Per synapse (bias as an input fixed at 1): p = dv/dw, lam = eligibility.
    p = [np.zeros((n, W[0].shape[0] + 1, hidden)), np.zeros((n, hidden + 1, out))]
    lam = [np.zeros_like(p[0]), np.zeros_like(p[1])]
    grad = [np.zeros(p[0].shape[1:]), np.zeros(p[1].shape[1:])]
    energy = 0.0
    for t in range(STEPS):
        _, a, v_in = fire(v_in, 0.5 * x)
        q_h = a @ W[0] + b[0]
        u_pred, s_pred, v_pred = fire(v_pred, q_h)
        _, h, v_rep = fire(v_rep, q_h + f)
        u_out, s_out, v_out = fire(v_out, h @ W[1] + b[1])
        teacher = target if t % 4 == 3 else 0.0
        e_h += ALPHA * (h - s_pred - e_h)
        e_y += ALPHA * (teacher - s_out - e_y)
        for layer, (pre, u, error) in enumerate([(a, u_pred, e_h), (h, u_out, e_y)]):
            d = p[layer] + np.concatenate([pre, np.ones((n, 1))], axis=1)[:, :, None]
            k = slope(u)[:, None, :] * d
            p[layer] = d - k
            lam[layer] += ALPHA * (k - lam[layer])
            grad[layer] -= np.einsum("nj,nij->ij", error, lam[layer])
        energy += 0.5 * (np.sum(e_h ** 2) + np.sum(e_y ** 2))
        f = np.clip(gain * (e_y * slope(u_out)) @ W[1].T - 0.25 * e_h, -0.5, 0.5)
    scale = n * STEPS
    return energy / scale, [g[:-1] / scale for g in grad], [g[-1] / scale for g in grad]


class CausalPCTests(unittest.TestCase):
    def test_slope_and_default_gain(self):
        u = np.array([-0.3, 0.5, 1.0, 1.7])
        np.testing.assert_allclose(threshold_slope(u - 1.0), slope(u))
        self.assertEqual(CausalPC((3, 2, 2)).feedback_gain, 8.0)

    def test_worked_example_in_notes(self):
        # Section 3: the synapse fires at t=0 (u=0.5); others push u to 1 at t=1.
        trace = SynapticEligibility(1, 1, 1, threshold=1.0, alpha=ALPHA)
        trace.accumulate(np.array([[1.0]]), np.array([[slope(0.5)]]), np.zeros((1, 1)))
        self.assertAlmostEqual(trace.trace[0, 0, 0], ALPHA * 0.125)
        trace.accumulate(np.array([[0.0]]), np.array([[slope(1.0)]]), np.zeros((1, 1)))
        self.assertAlmostEqual(trace.trace[0, 0, 0], (1 - ALPHA) * ALPHA * 0.125 + ALPHA * 0.4375)
        self.assertAlmostEqual(trace.trace[0, 0, 0], 0.2020, places=4)

    def test_batch_matches_notes(self):
        rng = np.random.default_rng(7)
        model = CausalPC((5, 4, 3), seed=3)
        # Push the biases up so the small net actually spikes and learns.
        model.biases[0][:] = 0.3
        model.biases[1][:] = 0.2
        x = rng.integers(0, 17, size=(6, 5)) / 16
        target = np.eye(3)[rng.integers(0, 3, size=6)]
        W = [w.copy() for w in model.weights]
        b = [v.copy() for v in model.biases]
        energy, dw, db = model.loss_and_gradients(x, target)
        expected_energy, expected_dw, expected_db = notes_gradients(W, b, x, target)
        self.assertAlmostEqual(energy, expected_energy, places=12)
        for got, want in zip(dw + db, expected_dw + expected_db):
            self.assertGreater(np.abs(want).max(), 0.0)  # both layers really learn
            np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-13)

    @unittest.skipUnless(CHECK.exists(), "run `contest.py prepare` first")
    def test_published_check_is_current(self):
        # Regenerating must reproduce the file handed to participants.
        from contest import make_checks
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "check.npz"
            make_checks(fresh)
            with np.load(CHECK) as published, np.load(fresh) as regenerated:
                self.assertEqual(sorted(published.files), sorted(regenerated.files))
                for key in published.files:
                    np.testing.assert_allclose(published[key], regenerated[key], rtol=0, atol=1e-12,
                                               err_msg=key)

    @unittest.skipUnless(CHECK.exists(), "run `contest.py prepare` first")
    def test_published_small_case_matches_notes(self):
        with np.load(CHECK) as c:
            W = [c["weight_0"].copy(), c["weight_1"].copy()]
            b = [c["bias_0"].copy(), c["bias_1"].copy()]
            target = np.eye(2)[c["small_y"]]
            energy, dw, db = notes_gradients(W, b, c["small_x"], target)
            self.assertAlmostEqual(energy, float(c["small_energy"]), places=12)
            for layer in range(2):
                np.testing.assert_allclose(W[layer] - dw[layer], c[f"updated_weight_{layer}"], atol=1e-12)
                np.testing.assert_allclose(b[layer] - db[layer], c[f"updated_bias_{layer}"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
