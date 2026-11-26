"""Small NumPy MLP: tanh hidden layers, linear output, manual backpropagation.

Samples are rows. Loss = mean(0.5 * sum((prediction - target)**2)).
The linear output and squared error give the later PC baseline a simple target.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

def relu(x):
  return np.maximum(0, x)

def relu_grad(x):
  return (x > 0).astype(x.dtype)

class MLP:
    def __init__(self, sizes: tuple[int, ...], seed: int = 42):
        if len(sizes) < 2 or any(size <= 0 for size in sizes):
            raise ValueError("sizes must contain at least two positive dimensions")
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # Xavier uniform initialization; biases start at zero.
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-bound, bound, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

    def forward(self, x: Array) -> list[Array]:
        """Return input, hidden activations, and the linear output."""
        activations = [x]
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ weight + bias
            # activations.append(np.tanh(z) if i < len(self.weights) - 1 else z)
            # We can use ReLU too
            activations.append(relu(z) if i < len(self.weights) - 1 else z)
        return activations

    def predict(self, x: Array) -> NDArray[np.int64]:
        return self.forward(x)[-1].argmax(axis=1)

    def loss_and_gradients(self, x: Array, target: Array):
        activations = self.forward(x)
        error = activations[-1] - target
        loss = float(0.5 * np.mean(np.sum(error * error, axis=1)))
        delta = error / len(x)
        grad_weights = [np.empty_like(w) for w in self.weights]
        grad_biases = [np.empty_like(b) for b in self.biases]
        for i in range(len(self.weights) - 1, -1, -1):
            grad_weights[i] = activations[i].T @ delta
            grad_biases[i] = delta.sum(axis=0)
            if i > 0:
                # tanh'(z) = 1 - tanh(z)**2; use the cached activation.
                # delta = (delta @ self.weights[i].T) * (1.0 - activations[i] ** 2)
                # We can use ReLU too
                delta = (delta @ self.weights[i].T) * relu_grad(activations[i])
        return loss, grad_weights, grad_biases

    def step(self, grad_weights: list[Array], grad_biases: list[Array], lr: float):
        for weight, bias, dw, db in zip(
            self.weights, self.biases, grad_weights, grad_biases
        ):
            weight -= lr * dw
            bias -= lr * db

    def state_dict(self) -> dict[str, Array]:
        return {
            **{f"weight_{i}": w.copy() for i, w in enumerate(self.weights)},
            **{f"bias_{i}": b.copy() for i, b in enumerate(self.biases)},
        }

    def load_state_dict(self, state: dict[str, Array]):
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            weight[...] = state[f"weight_{i}"]
            bias[...] = state[f"bias_{i}"]
