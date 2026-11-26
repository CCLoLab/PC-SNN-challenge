import unittest

import numpy as np

from feedforward_snn import FeedforwardSNN
from if_neuron import IFNeuron


class FeedforwardSNNTests(unittest.TestCase):
    def test_delta_charge_is_not_multiplied_by_dt(self):
        neuron = IFNeuron((1,), threshold=1)
        np.testing.assert_array_equal(neuron.step_charge(np.array([1.25])), [True])
        np.testing.assert_allclose(neuron.voltage, [0.25])

    def test_linear_signed_output(self):
        model = FeedforwardSNN([np.array([[1., -1.]])], [np.zeros(2)], dt=0.125, threshold=0.25)
        result = model.run(np.array([[1.0]]), steps=8)
        np.testing.assert_array_equal(result.input_counts, [[4]])
        np.testing.assert_array_equal(result.output_positive_counts, [[4, 0]])
        np.testing.assert_array_equal(result.output_negative_counts, [[0, 4]])
        np.testing.assert_allclose(result.scores, [[1.0, -1.0]])

    def test_hidden_layer_and_reset(self):
        weights = [np.array([[0.5]]), np.array([[1., -1.]])]
        biases = [np.zeros(1), np.zeros(2)]
        model = FeedforwardSNN(weights, biases, dt=0.125, threshold=0.25)
        first = model.run(np.array([[1.0]]), 8)
        second = model.run(np.array([[1.0]]), 8)
        np.testing.assert_allclose(first.scores, [[0.5, -0.5]])
        np.testing.assert_array_equal(first.scores, second.scores)
        np.testing.assert_array_equal(first.hidden_counts[0], [[2]])
        for before, after in zip(weights, model.weights):
            np.testing.assert_array_equal(before, after)

    def test_bias_current_without_input_spikes(self):
        model = FeedforwardSNN([np.zeros((1, 1))], [np.array([-1.])], dt=0.125, threshold=0.25)
        result = model.run(np.zeros((1, 1)), 8)
        np.testing.assert_array_equal(result.input_counts, [[0]])
        np.testing.assert_allclose(result.scores, [[-1.]])

    def test_overload_is_reported(self):
        model = FeedforwardSNN([np.array([[20.]]), np.ones((1, 1))],
                               [np.zeros(1), np.zeros(1)], dt=0.125, threshold=0.25)
        result = model.run(np.ones((1, 1)), 8)
        self.assertGreater(result.max_pending_thresholds[1], 1)

    def test_reject_invalid_input(self):
        model = FeedforwardSNN([np.ones((1, 1))], [np.zeros(1)])
        for value in (np.array([[-1.]]), np.array([[np.nan]]), np.empty((0, 1))):
            with self.assertRaises(ValueError):
                model.run(value)
        with self.assertRaises(ValueError):
            model.run(np.ones((1, 1)), steps=0)


if __name__ == "__main__":
    unittest.main()
