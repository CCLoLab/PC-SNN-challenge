"""Check spike-driven state/weight updates, clamping and encoding limits."""
import unittest
from unittest.mock import patch

import numpy as np

from pc import PC
from spiking_pc import SpikingPC


class SpikingPCTests(unittest.TestCase):
    def test_one_step_feedback_is_scaled_spike(self):
        model = SpikingPC((1, 1, 1), inference_steps=1, dt=0.1, threshold=0.1)
        for weight in model.weights:
            weight.fill(1.0)
        states, _ = model.infer(np.array([[1.0]]), np.array([[2.0]]))
        np.testing.assert_allclose(states[1], [[1.1]])
        self.assertEqual(model.spike_history[0]["positive_spikes"], 1)

    def test_no_spikes_means_no_state_or_weight_update(self):
        model = SpikingPC((2, 3, 2), inference_steps=5, dt=0.01,
                          threshold=1e6, readout_steps=5)
        x = np.array([[0.3, 0.7]])
        target = np.array([[0.0, 1.0]])
        hidden = model.forward(x)[1]
        with patch.object(PC, "state_gradients", side_effect=AssertionError("analog states")), \
             patch.object(PC, "parameter_gradients", side_effect=AssertionError("analog learning")):
            states, _ = model.infer(x, target)
            dw, db = model.parameter_gradients(states)
        np.testing.assert_array_equal(states[1], hidden)
        for value in dw + db:
            np.testing.assert_array_equal(value, np.zeros_like(value))

    def test_batches_reset_neurons_and_preserve_boundaries_weights(self):
        model = SpikingPC((2, 3, 2), inference_steps=20)
        x = np.array([[0.1, 0.9], [0.6, 0.2]])
        target = np.eye(2)
        original = model.state_dict()
        first, energy = model.infer(x, target)
        second, repeated_energy = model.infer(x, target)
        np.testing.assert_array_equal(first[0], x)
        np.testing.assert_array_equal(first[-1], target)
        np.testing.assert_array_equal(energy, repeated_energy)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        for key, value in original.items():
            np.testing.assert_array_equal(value, model.state_dict()[key])

    def test_fixed_state_readout_uses_exponential_trace(self):
        model = SpikingPC((1, 1), dt=0.125, threshold=0.0625,
                          readout_steps=8, trace_tau=0.5)
        model.weights[0].fill(0)
        states = [np.array([[1.0]]), np.array([[0.25]])]
        dw, db = model.parameter_gradients(states)
        # Exactly one spike at steps 2, 4, 6, 8 (binary-exact inputs).
        decay = np.exp(-model.dt / model.trace_tau)
        spike_steps = np.array([2, 4, 6, 8])
        pulse_amplitude = model.threshold / model.dt
        expected = (1 - decay) * pulse_amplitude * np.sum(decay ** (8 - spike_steps))
        np.testing.assert_allclose(dw[0], [[-expected]], atol=1e-12)
        np.testing.assert_allclose(db[0], [-expected], atol=1e-12)
        # Unlike the count-based decoder, recent spike timing matters.
        self.assertGreater(abs(expected - 0.25), 1e-3)
        self.assertLess(model.readout_max_pending_thresholds, 1.0)



if __name__ == "__main__":
    unittest.main()
