"""Verify IF integration, soft reset and charge validation."""
import unittest

import numpy as np

from if_neuron import IFNeuron


class IFTests(unittest.TestCase):
    def test_threshold_and_soft_reset(self):
        neuron = IFNeuron((2,), threshold=1.0)
        np.testing.assert_array_equal(neuron.step(np.array([0.5, 1.5]), 1.0), [False, True])
        np.testing.assert_array_equal(neuron.voltage, [0.5, 0.5])
        np.testing.assert_array_equal(neuron.step(np.array([0.5, 0.5]), 1.0), [True, True])
        np.testing.assert_array_equal(neuron.voltage, [0.0, 0.0])

    def test_single_spike_per_step_leaves_overload_backlog(self):
        neuron = IFNeuron((1,), threshold=1.0)
        np.testing.assert_array_equal(neuron.step(np.array([5.0]), 1.0), [True])
        np.testing.assert_array_equal(neuron.voltage, [4.0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            IFNeuron((1,), threshold=0)
        neuron = IFNeuron((1,))
        with self.assertRaises(ValueError):
            neuron.step(np.zeros(2), 0.1)
        with self.assertRaises(ValueError):
            neuron.step(np.ones(1), 0)
        with self.assertRaises(ValueError):
            neuron.step(np.array([np.nan]), 0.1)


if __name__ == "__main__":
    unittest.main()
