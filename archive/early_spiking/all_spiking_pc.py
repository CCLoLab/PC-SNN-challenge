"""Experimental PC-inspired training with IF representations AND IF errors.

All represented activities come from filtered signed spikes, not freely
updated continuous hidden states. Weights are fixed within a presentation.
Learning averages local pre-trace * error-trace products after burn-in.
This is a heuristic trace-current model, NOT a proof of BP/PC equivalence,
not the published SNN-PC algorithm, and not delta-synapse training.
"""
import numpy as np

from if_neuron import IFNeuron
from signed_error_if import SignedErrorIF as SignedIFPopulation
from mlp import MLP, relu, relu_grad
from spike_trace import ErrorTrace


class AllSpikingPC(MLP):
    # MLP supplies ONLY random initialization, storage and parameter stepping.
    # Its forward() and BP methods are not used in simulate().
    def __init__(self, sizes=(64, 32, 10), seed=42, dt=0.01,
                 threshold=0.02, activity_tau=0.1, error_tau=0.05):
        super().__init__(sizes, seed)
        for value in (dt, threshold, activity_tau, error_tau):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("dt, threshold and time constants must be positive")
        self.dt = dt
        self.threshold = threshold
        self.activity_tau = activity_tau
        self.error_tau = error_tau

    def simulate(self, x, target=None, steps=200, burn_in=100):
        x = np.asarray(x, dtype=np.float64)
        if (x.ndim != 2 or len(x) == 0 or x.shape[1] != self.weights[0].shape[0]
                or not np.isfinite(x).all() or np.any(x < 0)):
            raise ValueError("invalid nonnegative input batch")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        training = target is not None
        if training:
            target = np.asarray(target, dtype=np.float64)
            if (target.shape != (len(x), self.weights[-1].shape[1])
                    or not np.isfinite(target).all()):
                raise ValueError("invalid target")
            if not isinstance(burn_in, (int, np.integer)) or not 0 <= burn_in < steps:
                raise ValueError("burn_in must be an integer in [0, steps)")
        batch = len(x)
        input_neuron = IFNeuron(x.shape, self.threshold)
        input_trace = ErrorTrace(x.shape, self.dt, self.activity_tau)
        representation_neurons = []
        activity_traces = []
        error_neurons = []
        error_traces = []
        signed_counts = []
        for weight in self.weights:
            shape = (batch, weight.shape[1])
            representation_neurons.append(SignedIFPopulation(shape, self.threshold))
            activity_traces.append(ErrorTrace(shape, self.dt, self.activity_tau))
            signed_counts.append(np.zeros(shape))
            if training:
                error_neurons.append(SignedIFPopulation(shape, self.threshold))
                error_traces.append(ErrorTrace(shape, self.dt, self.error_tau))
        dw, db = [], []
        for weight, bias in zip(self.weights, self.biases):
            dw.append(np.zeros_like(weight))
            db.append(np.zeros_like(bias))
        error_energy_sum = 0.0
        representation_spikes = 0
        error_spikes = 0
        max_pending = 0.0
        for t in range(steps):
            input_spikes = input_neuron.step(x, self.dt)
            input_trace.step(self.threshold / self.dt * input_spikes)
            if training:
                # Teacher drives an IF population; only its trace enters errors.
                positive, negative = representation_neurons[-1].step(target, self.dt)
                activity_traces[-1].step(representation_neurons[-1].decode(positive, negative, self.dt))
                signed_counts[-1] += positive.astype(float) - negative.astype(float)
                representation_spikes += int(positive.sum() + negative.sum())
            states = [input_trace.value]
            for trace in activity_traces:
                states.append(trace.value)
            predictions, derivatives = [], []
            for i in range(len(self.weights)):
                z = states[i] @ self.weights[i] + self.biases[i]
                if i < len(self.weights) - 1:
                    predictions.append(relu(z))
                    derivatives.append(relu_grad(z))
                else:
                    predictions.append(z)
                    derivatives.append(np.ones_like(z))
            messages = []
            if training:
                for i in range(len(self.weights)):
                    error = states[i + 1] - predictions[i]
                    positive, negative = error_neurons[i].step(error, self.dt)
                    pulse = error_neurons[i].decode(positive, negative, self.dt)
                    error_traces[i].step(pulse)
                    messages.append(error_traces[i].value * derivatives[i])
                    error_spikes += int(positive.sum() + negative.sum())
                    if t >= burn_in:
                        error_energy_sum += 0.5 * float(np.sum(error ** 2)) / batch
                if t >= burn_in:
                    # All factors are local spike traces; no derivative of IF dynamics.
                    for i in range(len(self.weights)):
                        dw[i] -= states[i].T @ messages[i] / batch
                        db[i] -= messages[i].mean(axis=0)
            currents = []
            active_layers = len(self.weights) - 1 if training else len(self.weights)
            for i in range(active_layers):
                if training:
                    # PC-inspired relaxation drive. In a rate approximation:
                    # tau * dr/dt ~ -error + feedback. No free r += ... update.
                    feedback = messages[i + 1] @ self.weights[i + 1].T
                    current = states[i + 1] - error_traces[i].value + feedback
                else:
                    # Inference is strictly feedforward; no errors or teacher.
                    current = predictions[i]
                currents.append(current)
            for i in range(active_layers):
                positive, negative = representation_neurons[i].step(currents[i], self.dt)
                pulse = representation_neurons[i].decode(positive, negative, self.dt)
                activity_traces[i].step(pulse)
                signed_counts[i] += positive.astype(float) - negative.astype(float)
                representation_spikes += int(positive.sum() + negative.sum())
            for population in representation_neurons + error_neurons:
                pending = max(float(population.positive.voltage.max()),
                              float(population.negative.voltage.max())) / self.threshold
                max_pending = max(max_pending, pending)
            if not all(np.isfinite(trace.value).all() for trace in activity_traces):
                raise FloatingPointError("non-finite activity trace")
        if training:
            samples = steps - burn_in
            for i in range(len(self.weights)):
                dw[i] /= samples
                db[i] /= samples
        scores = self.threshold * signed_counts[-1] / (steps * self.dt)
        return {"scores": scores, "dw": dw, "db": db,
                "mean_error_energy": error_energy_sum / (steps - burn_in) if training else None,
                "representation_spikes": representation_spikes, "error_spikes": error_spikes,
                "max_pending_thresholds": max_pending}
