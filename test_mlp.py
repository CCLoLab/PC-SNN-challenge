"""Check manual BP against finite differences, without autograd."""
import unittest

import numpy as np

from data import load_data
from mlp import MLP


class MLPTests(unittest.TestCase):
    def test_all_parameter_gradients(self):
        # Two hidden layers exercise chain rule, ReLU derivatives and biases.
        model = MLP((3, 4, 2, 2), seed=7)
        rng = np.random.default_rng(9)
        x = rng.normal(size=(5, 3))
        target = rng.normal(size=(5, 2))
        _, dw, db = model.loss_and_gradients(x, target)
        epsilon = 1e-6
        for parameter, analytic in zip(model.weights + model.biases, dw + db):
            numeric = np.empty_like(parameter)
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                plus = model.loss_and_gradients(x, target)[0]
                parameter[index] = original - epsilon
                minus = model.loss_and_gradients(x, target)[0]
                parameter[index] = original
                numeric[index] = (plus - minus) / (2 * epsilon)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)

    def test_splits_are_disjoint_and_repeatable(self):
        first, second = load_data(), load_data()
        groups = (first.train_indices, first.val_indices, first.test_indices)
        self.assertEqual(len(set(np.concatenate(groups))), 1797)
        self.assertEqual(sum(map(len, groups)), 1797)
        np.testing.assert_array_equal(first.train_indices, second.train_indices)
        np.testing.assert_array_equal(first.val_indices, second.val_indices)
        np.testing.assert_array_equal(first.test_indices, second.test_indices)
        for x in (first.x_train, first.x_val, first.x_test):
            self.assertTrue(np.all((x >= 0) & (x <= 1)))


if __name__ == "__main__":
    unittest.main()
