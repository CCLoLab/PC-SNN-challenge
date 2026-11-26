"""Hybrid PC: continuous representation states, signed IF error populations.

Inference uses ONLY decoded error spikes to move hidden states. Learning uses
an exponential error trace from a separate, fixed-state readout window. There is no analog
error fallback, no autograd/BP, and no claim of STDP or fully spiking inference.
"""
import numpy as np

from signed_error_if import SignedErrorIF
from mlp import relu_grad
from pc import PC
from spike_trace import ErrorTrace


class SpikingPC(PC):
    def __init__(self, sizes, seed=42, inference_steps=300, dt=0.01,
                 threshold=0.02, readout_steps=100, trace_tau=0.1):
        super().__init__(sizes, seed, inference_steps, dt)
        if not np.isfinite(threshold) or threshold <= 0 or readout_steps < 1:
            raise ValueError("threshold and readout_steps must be positive")
        if not np.isfinite(trace_tau) or trace_tau <= 0:
            raise ValueError("trace_tau must be finite and positive")
        self.trace_tau = trace_tau
        self.threshold = threshold
        self.readout_steps = readout_steps
        self.spike_history = []

    def make_error_neurons(self, states):
        neurons = []
        for state in states[1:]:
            neurons.append(SignedErrorIF(state.shape, self.threshold))
        return neurons

    def activation_derivatives(self, states):
        derivatives = []
        for i in range(len(self.weights)):
            z = states[i] @ self.weights[i] + self.biases[i]
            if i < len(self.weights) - 1:
                derivative = relu_grad(z)
            else:
                derivative = np.ones_like(z)
            derivatives.append(derivative)
        return derivatives

    def infer(self, x, target):
        states = self.forward(x)
        states[0] = x.copy()
        if target.shape != states[-1].shape:
            raise ValueError("target must have shape (batch, output_units)")
        states[-1] = target.copy()
        # A new batch starts with zero IF voltages; no sample-to-sample carryover.
        neurons = self.make_error_neurons(states)
        self.spike_history = []
        energies = [self.energy(states)]
        for step in range(self.inference_steps):
            errors, _ = self.errors_and_messages(states)
            derivatives = self.activation_derivatives(states)
            pulse_errors = []
            messages = []
            positive_count = 0
            negative_count = 0
            max_pending_thresholds = 0.0
            for i in range(len(neurons)):
                positive, negative = neurons[i].step(errors[i], self.dt)
                pulse_error = neurons[i].decode(positive, negative, self.dt)
                pulse_errors.append(pulse_error)
                messages.append(pulse_error * derivatives[i])
                positive_count += int(positive.sum())
                negative_count += int(negative.sum())
                pending = max(float(neurons[i].positive.voltage.max()),
                              float(neurons[i].negative.voltage.max()))
                max_pending_thresholds = max(max_pending_thresholds, pending / self.threshold)
            # All spike messages use the old states. Then update synchronously.
            gradients = []
            for l in range(1, len(states) - 1):
                own_error = pulse_errors[l - 1]
                feedback = messages[l] @ self.weights[l].T
                gradients.append(own_error - feedback)
            for l, gradient in enumerate(gradients, start=1):
                states[l] -= self.dt * gradient
            energy = self.energy(states)
            if not np.isfinite(energy):
                raise FloatingPointError("Spiking PC diverged; inspect dt and threshold")
            energies.append(energy)
            self.spike_history.append({"step": step + 1,
                                       "positive_spikes": positive_count,
                                       "negative_spikes": negative_count,
                                       "max_pending_thresholds": max_pending_thresholds})
        return states, energies

    def parameter_gradients(self, states):
        """Freeze final states; low-pass filter fresh IF error pulses.

        IF voltages and traces reset at the start of this readout. The final
        trace is used directly: no spike-count averaging or residual-voltage
        correction. A short window can retain a zero-start transient.
        """
        errors, _ = self.errors_and_messages(states)
        derivatives = self.activation_derivatives(states)
        neurons = self.make_error_neurons(states)
        traces = []
        for error in errors:
            traces.append(ErrorTrace(error.shape, self.dt, self.trace_tau))
        for _ in range(self.readout_steps):
            for i in range(len(neurons)):
                positive, negative = neurons[i].step(errors[i], self.dt)
                pulse_error = neurons[i].decode(positive, negative, self.dt)
                traces[i].step(pulse_error)
        batch_size = states[0].shape[0]
        dw = []
        db = []
        for i in range(len(self.weights)):
            filtered_error = traces[i].value
            message = filtered_error * derivatives[i]
            dw.append(-(states[i].T @ message) / batch_size)
            db.append(-message.mean(axis=0))
        # >=1 means the one-spike-per-step limit left an overload backlog.
        self.readout_max_pending_thresholds = 0.0
        for neuron in neurons:
            pending = max(float(neuron.positive.voltage.max()),
                          float(neuron.negative.voltage.max()))
            self.readout_max_pending_thresholds = max(
                self.readout_max_pending_thresholds, pending / self.threshold)
        return dw, db
