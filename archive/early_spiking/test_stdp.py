import unittest

import numpy as np

from stdp import PairSTDP


class STDPTests(unittest.TestCase):
    def test_pre_before_post_potentiates(self):
        rule = PairSTDP(1, 1, 1)
        rule.step([[1]], [[0]])
        rule.step([[0]], [[0]])
        increment = rule.step([[0]], [[1]])
        np.testing.assert_allclose(increment, [[[np.exp(-0.002 / 0.02)]]])

    def test_post_before_pre_depresses(self):
        rule = PairSTDP(1, 1, 1)
        rule.step([[0]], [[1]])
        rule.step([[0]], [[0]])
        increment = rule.step([[1]], [[0]])
        np.testing.assert_allclose(increment, [[[-np.exp(-0.002 / 0.02)]]])

    def test_same_bin_has_no_zero_lag_pair(self):
        rule = PairSTDP(1, 1, 1)
        np.testing.assert_array_equal(rule.step([[1]], [[1]]), [[[0]]])

    def test_larger_gap_means_smaller_pair_increment(self):
        short, long = PairSTDP(1, 1, 1), PairSTDP(1, 1, 1)
        for rule in (short, long):
            rule.step([[1]], [[0]])
        for _ in range(10):
            long.step([[0]], [[0]])
        self.assertGreater(short.step([[0]], [[1]])[0, 0, 0],
                           long.step([[0]], [[1]])[0, 0, 0])

    def test_delayed_modulation_and_decay(self):
        rule = PairSTDP(1, 1, 1)
        rule.step([[1]], [[0]])
        rule.step([[0]], [[1]])
        before = rule.eligibility.copy()
        rule.step([[0]], [[0]])
        np.testing.assert_allclose(rule.eligibility, before * np.exp(-0.001 / 0.1))
        positive = rule.modulated_update([[1]])
        negative = rule.modulated_update([[-1]])
        np.testing.assert_allclose(positive, -negative)
        np.testing.assert_array_equal(rule.modulated_update([[0]]), [[0]])
        rule.reset()
        np.testing.assert_array_equal(rule.eligibility, [[[0]]])

    def test_synapse_specific_eligibility(self):
        rule = PairSTDP(1, 2, 2)
        rule.step([[1, 0]], [[0, 0]])
        rule.step([[0, 0]], [[0, 1]])
        self.assertGreater(rule.eligibility[0, 0, 1], 0)
        self.assertEqual(np.count_nonzero(rule.eligibility), 1)


if __name__ == "__main__":
    unittest.main()
