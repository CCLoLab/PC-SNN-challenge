"""Frozen-weight feedforward IF inference, independent of the training rule.

Pixels drive input IF encoders. Every synaptic spike produces a voltage jump
threshold * weight, with no synaptic filter. Bias is a constant current dt*b.
Hidden units are positive-spiking IF; output uses positive/negative IF pairs
so the original linear scores can be represented, including negative values.
"""
from dataclasses import dataclass

import numpy as np

from if_neuron import IFNeuron


@dataclass
class SNNResult:
    scores: np.ndarray
    predictions: np.ndarray
    input_counts: np.ndarray
    hidden_counts: list
    output_positive_counts: np.ndarray
    output_negative_counts: np.ndarray
    max_pending_thresholds: list


class FeedforwardSNN:
    def __init__(self, weights, biases, dt=0.01, threshold=0.05):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("dt and threshold must be finite and positive")
        if len(weights) == 0 or len(weights) != len(biases):
            raise ValueError("need matching nonempty weight/bias lists")
        self.weights = []
        self.biases = []
        previous_width = None
        for weight, bias in zip(weights, biases):
            weight = np.array(weight, dtype=np.float64, copy=True)
            bias = np.array(bias, dtype=np.float64, copy=True)
            if (weight.ndim != 2 or min(weight.shape) < 1
                    or bias.shape != (weight.shape[1],)
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                raise ValueError("invalid weight or bias")
            if previous_width is not None and weight.shape[0] != previous_width:
                raise ValueError("adjacent layer dimensions must match")
            self.weights.append(weight)
            self.biases.append(bias)
            previous_width = weight.shape[1]
        self.dt = dt
        self.threshold = threshold

    def run(self, x, steps=1000):
        x = np.asarray(x, dtype=np.float64)
        if (x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.weights[0].shape[0]
                or not np.isfinite(x).all() or np.any(x < 0)):
            raise ValueError("x must be a finite nonnegative (batch, input_units) array")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        batch = len(x)
        input_neurons = IFNeuron(x.shape, self.threshold)
        input_counts = np.zeros(x.shape, dtype=np.int64)
        hidden_neurons = []
        hidden_counts = []
        for weight in self.weights[:-1]:
            shape = (batch, weight.shape[1])
            hidden_neurons.append(IFNeuron(shape, self.threshold))
            hidden_counts.append(np.zeros(shape, dtype=np.int64))
        output_shape = (batch, self.weights[-1].shape[1])
        output_positive = IFNeuron(output_shape, self.threshold)
        output_negative = IFNeuron(output_shape, self.threshold)
        positive_counts = np.zeros(output_shape, dtype=np.int64)
        negative_counts = np.zeros(output_shape, dtype=np.int64)
        # Input, each hidden layer, positive output, negative output.
        populations = [input_neurons] + hidden_neurons + [output_positive, output_negative]
        max_pending = np.zeros(len(populations))

        for _ in range(steps):
            spikes = input_neurons.step(x, self.dt)
            input_counts += spikes
            # Zero-delay, feedforward cascade within each simulation step.
            for i in range(len(hidden_neurons)):
                charge = self.threshold * spikes.astype(np.float64) @ self.weights[i]
                charge += self.dt * self.biases[i]
                spikes = hidden_neurons[i].step_charge(charge)
                hidden_counts[i] += spikes
            # No access to labels, errors, PC inference, gradients or updates.
            charge = self.threshold * spikes.astype(np.float64) @ self.weights[-1]
            charge += self.dt * self.biases[-1]
            positive_counts += output_positive.step_charge(np.maximum(charge, 0.0))
            negative_counts += output_negative.step_charge(np.maximum(-charge, 0.0))
            for i, population in enumerate(populations):
                pending = float(population.voltage.max()) / self.threshold
                max_pending[i] = max(max_pending[i], pending)

        duration = steps * self.dt
        scores = self.threshold * (positive_counts - negative_counts) / duration
        return SNNResult(scores, scores.argmax(axis=1), input_counts, hidden_counts,
                         positive_counts, negative_counts, max_pending.tolist())
