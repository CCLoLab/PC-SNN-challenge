import unittest
from unittest.mock import patch

import numpy as np

from all_spiking_pc import AllSpikingPC
from signed_error_if import SignedErrorIF
from mlp import MLP


class AllSpikingTests(unittest.TestCase):
    def test_training_and_inference_never_call_analog_forward_or_bp(self):
        model = AllSpikingPC((2, 3, 2))
        x, target = np.array([[0.2, 0.8], [0.7, 0.1]]), np.eye(2)
        before = model.state_dict()
        with patch.object(MLP, "forward", side_effect=AssertionError("analog forward")), \
             patch.object(MLP, "loss_and_gradients", side_effect=AssertionError("BP")):
            result = model.simulate(x, target, steps=60, burn_in=30)
            prediction = model.simulate(x, steps=60)
        self.assertTrue(np.isfinite(prediction["scores"]).all())
        self.assertGreater(result["representation_spikes"], 0)
        self.assertGreater(result["error_spikes"], 0)
        self.assertTrue(any(np.any(g != 0) for g in result["dw"]))
        for key, value in before.items():
            np.testing.assert_array_equal(value, model.state_dict()[key])

    def test_no_error_spikes_means_no_learning(self):
        model = AllSpikingPC((2, 3, 2))
        def silent(population, error, dt):
            return np.zeros(error.shape, dtype=bool), np.zeros(error.shape, dtype=bool)
        with patch.object(SignedErrorIF, "step", silent):
            result = model.simulate(np.ones((1, 2)), np.array([[1., 0.]]), 20, 10)
        for gradient in result["dw"] + result["db"]:
            np.testing.assert_array_equal(gradient, np.zeros_like(gradient))

    def test_inference_has_no_error_spikes_and_resets(self):
        model = AllSpikingPC((2, 3, 2))
        first = model.simulate(np.ones((1, 2)), steps=60)
        second = model.simulate(np.ones((1, 2)), steps=60)
        self.assertEqual(first["error_spikes"], 0)
        np.testing.assert_array_equal(first["scores"], second["scores"])

    def test_burn_in_validation(self):
        model = AllSpikingPC((2, 2))
        with self.assertRaises(ValueError):
            model.simulate(np.ones((1, 2)), np.ones((1, 2)), steps=10, burn_in=10)


if __name__ == "__main__":
    unittest.main()
