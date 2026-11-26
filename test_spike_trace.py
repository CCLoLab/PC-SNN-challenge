import unittest

import numpy as np

from spike_trace import ErrorTrace


class ErrorTraceTests(unittest.TestCase):
    def test_signed_impulse_and_decay(self):
        trace = ErrorTrace((2,), dt=0.1, tau=0.5)
        alpha = 1 - np.exp(-0.2)
        np.testing.assert_allclose(trace.step(np.array([2.0, -2.0])), alpha * np.array([2.0, -2.0]))
        np.testing.assert_allclose(trace.step(np.zeros(2)), alpha * np.exp(-0.2) * np.array([2.0, -2.0]))
        trace.reset()
        np.testing.assert_array_equal(trace.value, [0, 0])

    def test_constant_input_transient(self):
        trace = ErrorTrace((1,), dt=0.1, tau=0.5)
        for _ in range(10):
            trace.step(np.array([3.0]))
        np.testing.assert_allclose(trace.value, [3 * (1 - np.exp(-2))])

    def test_recent_pulse_has_more_weight(self):
        early, late = ErrorTrace((1,), 0.1), ErrorTrace((1,), 0.1)
        early.step(np.ones(1))
        early.step(np.zeros(1))
        late.step(np.zeros(1))
        late.step(np.ones(1))
        self.assertGreater(late.value[0], early.value[0])

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ErrorTrace((1,), dt=0.1, tau=0)
        with self.assertRaises(ValueError):
            ErrorTrace((1,), dt=0, tau=0.1)
        trace = ErrorTrace((1,), dt=0.1)
        with self.assertRaises(ValueError):
            trace.step(np.ones(2))


if __name__ == "__main__":
    unittest.main()
