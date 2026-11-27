"""Continuous predictive coding with hard-clamped input and target.

For layer l (samples are rows):
    prediction[l] = f_l(state[l-1] @ W[l] + b[l])
    error[l] = state[l] - prediction[l]
    E = mean_batch(0.5 * sum_layers(sum_units(error[l]**2)))

Hidden f is ReLU; output f is identity. Hidden states are free real variables,
not constrained to stay nonnegative during inference. This hard-clamped PC
rule is NOT exactly BP.

Each training batch:
  1. Forward pass gives the initial states.
  2. Clamp state[0] to the input and state[L] to the one-hot target.
  3. Relax the hidden states for a fixed number of steps, weights fixed. With
     message[l] = error[l] * f_l'(z[l]), every hidden layer moves at once:
         state[l] -= dt * (error[l] - message[l+1] @ W[l+1].T)
     A fixed step count does not guarantee equilibrium; if it diverges, lower dt.
  4. Hold the states fixed and update the weights once:
         grad_W[l] = -state[l-1].T @ message[l] / B
         grad_b[l] = -mean_batch(message[l])
Evaluation never clamps the target: it is the plain MLP forward pass.
"""
from __future__ import annotations

import numpy as np

from mlp import MLP, relu, relu_grad


class PC(MLP):
    """Reuse initialization, feedforward prediction and SGD; replace learning."""

    def __init__(self, sizes, seed=42, inference_steps=30, dt=0.1):
        super().__init__(sizes, seed)
        if inference_steps < 1 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("inference_steps and dt must be positive")
        self.inference_steps = inference_steps
        self.dt = dt

    def errors_and_messages(self, states):
        """Local prediction errors and error times local activation derivative."""
        # states[i]: (batch, units_i); weights[i]: (units_i, units_i+1).
        # The outer lists hold different layers, NOT individual neurons.
        errors = []
        messages = []
        for i in range(len(self.weights)):
            z = states[i] @ self.weights[i] + self.biases[i]
            if i < len(self.weights) - 1:
                prediction = relu(z)
                derivative = relu_grad(z)
            else:
                prediction = z
                derivative = np.ones_like(z)

            error = states[i + 1] - prediction
            message = error * derivative
            errors.append(error)
            messages.append(message)
        return errors, messages

    def energy(self, states):
        errors, _ = self.errors_and_messages(states)
        squared_error = 0.0
        for error in errors:
            squared_error += np.sum(error ** 2)
        batch_size = states[0].shape[0]
        return float(0.5 * squared_error / batch_size)

    def state_gradients(self, states):
        """Per-sample dE_sample/dstate for hidden layers only (no batch scaling)."""
        errors, messages = self.errors_and_messages(states)
        gradients = []
        for l in range(1, len(states) - 1):
            own_error = errors[l - 1]
            feedback = messages[l] @ self.weights[l].T
            gradient = own_error - feedback
            gradients.append(gradient)
        return gradients

    def infer(self, x, target):
        """Feedforward init, clamp endpoints, synchronously relax hidden states."""
        # forward() creates fresh hidden/output arrays; copy the input too.
        states = self.forward(x)
        states[0] = x.copy()
        if target.shape != states[-1].shape:
            raise ValueError("target must have shape (batch, output_units)")
        states[-1] = target.copy()
        energies = [self.energy(states)]
        for _ in range(self.inference_steps):
            # Compute all derivatives BEFORE changing any hidden state.
            gradients = self.state_gradients(states)
            for l, gradient in enumerate(gradients, start=1):
                states[l] -= self.dt * gradient
            value = self.energy(states)
            if not np.isfinite(value):
                raise FloatingPointError("PC inference diverged; reduce dt")
            energies.append(value)
        return states, energies

    def parameter_gradients(self, states):
        """Partial dE/dW and dE/db with inferred states held fixed."""
        _, messages = self.errors_and_messages(states)
        batch = len(states[0])
        dw = []
        db = []
        for i in range(len(self.weights)):
            previous_state = states[i]
            message = messages[i]
            weight_gradient = -(previous_state.T @ message) / batch
            bias_gradient = -message.mean(axis=0)
            dw.append(weight_gradient)
            db.append(bias_gradient)
        return dw, db

    def loss_and_gradients(self, x, target):
        """PC learning only: infer states, then compute local parameter updates.

        Returned loss is inferred PC energy, NOT the feedforward task loss.
        No BP call and no differentiation through the inference iterations.
        """
        states, energies = self.infer(x, target)
        dw, db = self.parameter_gradients(states)
        return energies[-1], dw, db
