"""Finite-difference checks for the specified PC energy and local updates."""
import unittest
from unittest.mock import patch

import numpy as np

from mlp import MLP
from pc import PC


class PCTests(unittest.TestCase):
    def setUp(self):
        # Nonzero margins avoid testing a finite difference across ReLU's kink.
        self.model = PC((2, 3, 2, 2), seed=5, inference_steps=40, dt=0.05)
        self.x = np.array([[0.7, -0.2], [-0.4, 0.8]])
        self.target = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.states = [a.copy() for a in self.model.forward(self.x)]
        self.states[1] += np.array([[0.13, -0.21, 0.17], [0.11, 0.08, -0.13]])
        self.states[2] += np.array([[0.07, -0.12], [-0.08, 0.16]])
        self.states[-1] = self.target.copy()

    def numerical_gradient(self, array):
        numeric = np.empty_like(array)
        eps = 1e-6
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + eps
            plus = self.model.energy(self.states)
            array[index] = original - eps
            minus = self.model.energy(self.states)
            array[index] = original
            numeric[index] = (plus - minus) / (2 * eps)
        return numeric

    def test_hidden_state_gradients(self):
        for state, gradient in zip(self.states[1:-1], self.model.state_gradients(self.states)):
            # energy() is a batch MEAN, while state_gradients() is per-sample.
            np.testing.assert_allclose(gradient / len(self.x), self.numerical_gradient(state),
                                       rtol=1e-5, atol=1e-8)

    def test_parameter_gradients_with_states_fixed(self):
        dw, db = self.model.parameter_gradients(self.states)
        for parameter, gradient in zip(self.model.weights + self.model.biases, dw + db):
            np.testing.assert_allclose(gradient, self.numerical_gradient(parameter),
                                       rtol=1e-5, atol=1e-8)

    def test_inference_clamps_endpoints_and_preserves_weights(self):
        original = self.model.state_dict()
        states, energies = self.model.infer(self.x, self.target)
        np.testing.assert_array_equal(states[0], self.x)
        np.testing.assert_array_equal(states[-1], self.target)
        for name, value in self.model.state_dict().items():
            np.testing.assert_array_equal(value, original[name])
        self.assertLess(energies[-1], energies[0])
        # A property of this fixture/step size, not a guarantee for arbitrary dt.
        self.assertTrue(np.all(np.diff(energies) <= 1e-12))

    def test_learning_does_not_call_backprop(self):
        with patch.object(MLP, "loss_and_gradients", side_effect=AssertionError("BP called")):
            energy, dw, db = self.model.loss_and_gradients(self.x, self.target)
            self.model.step(dw, db, 0.01)
            self.assertTrue(np.isfinite(energy))

    def test_no_hidden_layer_matches_linear_squared_error_bp(self):
        pc, bp = PC((2, 2)), MLP((2, 2))
        pc_loss, pc_dw, pc_db = pc.loss_and_gradients(self.x, self.target)
        bp_loss, bp_dw, bp_db = bp.loss_and_gradients(self.x, self.target)
        self.assertAlmostEqual(pc_loss, bp_loss)
        np.testing.assert_allclose(pc_dw[0], bp_dw[0])
        np.testing.assert_allclose(pc_db[0], bp_db[0])


if __name__ == "__main__":
    unittest.main()
