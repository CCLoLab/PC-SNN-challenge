import unittest
from unittest.mock import patch

import numpy as np

from mlp import MLP
from stdp import PairSTDP
from stdp_pc import PositiveIFPopulation, STDPPC


class STDPPCtests(unittest.TestCase):
    def test_no_relu_or_backprop(self):
        model = STDPPC((2, 3, 2))
        x = np.array([[0.2, 0.8], [0.7, 0.1]])
        with patch("mlp.relu", side_effect=AssertionError("ReLU")), \
             patch("mlp.relu_grad", side_effect=AssertionError("ReLU derivative")), \
             patch.object(MLP, "forward", side_effect=AssertionError("analog forward")), \
             patch.object(MLP, "loss_and_gradients", side_effect=AssertionError("BP")):
            result = model.simulate(x, np.eye(2), steps=80, burn_in=30)
            prediction = model.simulate(x, steps=80)
        self.assertTrue(np.isfinite(prediction["scores"]).all())
        self.assertGreater(result["eligibility_bytes"], 0)
        self.assertTrue(any(np.any(g != 0) for g in result["dw"]))

    def test_zero_eligibility_means_zero_updates(self):
        # Amplitudes zero disable eligibility even if neurons and errors fire.
        model = STDPPC((2, 3, 2), a_plus=0, a_minus=0)
        result = model.simulate(np.array([[0.2, 0.8]]), np.array([[1., 0.]]), 60, 20)
        self.assertGreater(result["error_spikes"], 0)
        for gradient in result["dw"] + result["db"]:
            np.testing.assert_array_equal(gradient, np.zeros_like(gradient))

    def test_local_modulator_is_required(self):
        model = STDPPC((2, 3, 2))
        with patch.object(PairSTDP, "modulated_update",
                          lambda rule, modulator: np.zeros(rule.eligibility.shape[1:])):
            result = model.simulate(np.ones((1, 2)), np.array([[1., 0.]]), 60, 20)
        for gradient in result["dw"] + result["db"]:
            np.testing.assert_array_equal(gradient, np.zeros_like(gradient))

    def test_representations_do_not_emit_negative_spikes(self):
        neuron = PositiveIFPopulation((1,), threshold=0.1)
        positive, negative = neuron.step(np.array([-1.]), 0.2)
        np.testing.assert_array_equal(positive, [False])
        np.testing.assert_array_equal(negative, [False])
        self.assertLess(neuron.positive.voltage[0], 0)

    def test_inference_does_not_allocate_eligibility_or_change_weights(self):
        model = STDPPC((2, 3, 2))
        before = model.state_dict()
        first = model.simulate(np.ones((1, 2)), steps=30)
        second = model.simulate(np.ones((1, 2)), steps=30)
        self.assertEqual(first["eligibility_bytes"], 0)
        self.assertEqual(first["error_spikes"], 0)
        np.testing.assert_array_equal(first["scores"], second["scores"])
        for key, value in before.items():
            np.testing.assert_array_equal(value, model.state_dict()[key])

    def test_nudged_output_can_fire_and_update_for_wrong_class(self):
        model = STDPPC((1, 1, 2), teacher_mode="nudged", teacher_gain=0.1)
        model.weights[0][...] = 1.0
        model.weights[1][...] = [[0.2, 0.8]]
        result = model.simulate(np.array([[0.5]]), np.array([[1., 0.]]), 100, 30)
        self.assertGreater(result["output_spike_counts"][0, 1], 0)
        self.assertLess(result["mean_output_modulator"][0, 1], 0)
        # For this controlled fixture, SGD must strengthen the right class
        # and weaken the wrong one. Not a guarantee for arbitrary spike timing.
        self.assertLess(result["dw"][-1][0, 0], 0)
        self.assertGreater(result["dw"][-1][0, 1], 0)

    def test_teacher_gain_does_not_affect_inference(self):
        first = STDPPC((2, 3, 2), teacher_mode="nudged", teacher_gain=0.0)
        second = STDPPC((2, 3, 2), teacher_mode="nudged", teacher_gain=1.0)
        x = np.array([[0.2, 0.8]])
        np.testing.assert_array_equal(first.simulate(x, steps=60)["scores"],
                                      second.simulate(x, steps=60)["scores"])

    def test_public_prediction_uses_if_not_inherited_mlp(self):
        model = STDPPC((2, 3, 2), teacher_mode="nudged")
        x = np.array([[0.2, 0.8]])
        np.testing.assert_array_equal(model.predict(x, steps=30),
                                      model.simulate(x, steps=30)["scores"].argmax(axis=1))
        with self.assertRaises(NotImplementedError):
            model.forward(x)
        with self.assertRaises(NotImplementedError):
            model.loss_and_gradients(x, np.array([[1., 0.]]))


if __name__ == "__main__":
    unittest.main()
