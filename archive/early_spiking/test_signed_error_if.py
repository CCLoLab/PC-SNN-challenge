"""Signed IF error encoding used by the early experiments."""
import unittest

import numpy as np

from signed_error_if import SignedErrorIF


class SignedErrorIFTests(unittest.TestCase):
    def test_sign_channels_and_decode(self):
        neuron = SignedErrorIF((3,), threshold=1.0)
        counts = np.zeros(3)
        for _ in range(8):
            positive, negative = neuron.step(np.array([4.0, -2.0, 0.0]), 0.125)
            counts += positive.astype(float) - negative.astype(float)
        np.testing.assert_array_equal(counts, [4, -2, 0])
        np.testing.assert_array_equal(neuron.decode([True, False], [False, True], 0.125),
                                      [8.0, -8.0])

    def test_time_varying_signed_error_conserves_charge(self):
        rng = np.random.default_rng(1)
        neuron = SignedErrorIF((4, 3), threshold=0.1)
        integral = np.zeros((4, 3))
        emitted_charge = np.zeros((4, 3))
        for _ in range(300):
            error = rng.uniform(-3, 3, (4, 3))
            positive, negative = neuron.step(error, 0.01)
            integral += 0.01 * error
            emitted_charge += neuron.threshold * (positive.astype(float) - negative.astype(float))
        residual = neuron.positive.voltage - neuron.negative.voltage
        np.testing.assert_allclose(integral, emitted_charge + residual, atol=1e-12)
        self.assertTrue(np.all(neuron.positive.voltage < neuron.threshold))
        self.assertTrue(np.all(neuron.negative.voltage < neuron.threshold))
        neuron.reset()
        np.testing.assert_array_equal(neuron.positive.voltage, np.zeros((4, 3)))
        np.testing.assert_array_equal(neuron.negative.voltage, np.zeros((4, 3)))
