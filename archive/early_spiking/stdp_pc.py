"""Experimental IF-only PC-inspired dynamics with error-modulated pair STDP.

No ReLU or activation derivatives. Hidden representation neurons only emit
positive spikes; signed error neurons provide local modulation and feedback.
The target either hard-clamps output IF spikes or drives a separate teacher. This heuristic
is not guaranteed to follow a PC energy gradient or solve classification.
"""
import numpy as np

from if_neuron import IFNeuron
from signed_error_if import SignedErrorIF as SignedIFPopulation
from mlp import MLP
from stdp import PairSTDP
from spike_trace import ErrorTrace


class PositiveIFPopulation(SignedIFPopulation):
    """Use only the positive IF; negative input can inhibit its membrane."""
    def step(self, current, dt):
        positive = self.positive.step(current, dt)
        return positive, np.zeros(positive.shape, dtype=bool)


class STDPPC(MLP):
    # MLP supplies ONLY random initialization, storage and parameter stepping.
    # Its forward() and BP methods are not used in simulate().
    def __init__(self, sizes=(64, 32, 10), seed=42, dt=0.01,
                 threshold=0.02, activity_tau=0.1, error_tau=0.05, tau_pre=0.02, tau_post=0.02,
                 tau_eligibility=0.1, a_plus=1.0, a_minus=1.0,
                 teacher_mode="hard", teacher_gain=0.5):
        super().__init__(sizes, seed)
        for value in (dt, threshold, activity_tau, error_tau):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("dt, threshold and time constants must be positive")
        self.dt = dt
        self.threshold = threshold
        self.activity_tau = activity_tau
        self.error_tau = error_tau
        # Validate and save pair-rule parameters, including same-bin convention.
        PairSTDP(1, 1, 1, dt, tau_pre, tau_post, tau_eligibility, a_plus, a_minus)
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.tau_eligibility = tau_eligibility
        self.a_plus = a_plus
        self.a_minus = a_minus
        if teacher_mode not in ("hard", "nudged") or not np.isfinite(teacher_gain) or teacher_gain < 0:
            raise ValueError("invalid teacher mode or nonnegative teacher gain")
        self.teacher_mode = teacher_mode
        self.teacher_gain = teacher_gain

    def forward(self, x):
        raise NotImplementedError("STDPPC has no analog forward; use simulate() or predict()")

    def loss_and_gradients(self, x, target):
        raise NotImplementedError("STDPPC does not use BP; use simulate(x, target)")

    def predict(self, x, steps=400):
        return self.simulate(x, steps=steps)["scores"].argmax(axis=1)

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
                    or not np.isfinite(target).all() or np.any(target < 0)):
                raise ValueError("invalid target")
            if not isinstance(burn_in, (int, np.integer)) or not 0 <= burn_in < steps:
                raise ValueError("burn_in must be an integer in [0, steps)")
        batch = len(x)
        input_neuron = IFNeuron(x.shape, self.threshold)
        input_trace = ErrorTrace(x.shape, self.dt, self.activity_tau)
        if training and self.teacher_mode == "nudged":
            teacher_neuron = IFNeuron(target.shape, self.threshold)
            teacher_trace = ErrorTrace(target.shape, self.dt, self.activity_tau)
        representation_neurons = []
        activity_traces = []
        error_neurons = []
        error_traces = []
        signed_counts = []
        for weight in self.weights:
            shape = (batch, weight.shape[1])
            representation_neurons.append(PositiveIFPopulation(shape, self.threshold))
            activity_traces.append(ErrorTrace(shape, self.dt, self.activity_tau))
            signed_counts.append(np.zeros(shape))
            if training:
                error_neurons.append(SignedIFPopulation(shape, self.threshold))
                error_traces.append(ErrorTrace(shape, self.dt, self.error_tau))
        dw, db = [], []
        for weight, bias in zip(self.weights, self.biases):
            dw.append(np.zeros_like(weight))
            db.append(np.zeros_like(bias))
        plasticity = []
        if training:
            for weight in self.weights:
                # Extra always-spiking presynaptic unit supplies bias eligibility.
                plasticity.append(PairSTDP(batch, weight.shape[0] + 1, weight.shape[1],
                                          self.dt, self.tau_pre, self.tau_post,
                                          self.tau_eligibility, self.a_plus, self.a_minus))
        eligibility_bytes = sum(rule.eligibility.nbytes for rule in plasticity)
        error_energy_sum = 0.0
        representation_spikes = 0
        error_spikes = 0
        max_pending = 0.0
        output_modulator_sum = np.zeros((batch, self.weights[-1].shape[1]))
        for t in range(steps):
            post_events = [None] * len(self.weights)
            input_spikes = input_neuron.step(x, self.dt)
            input_trace.step(self.threshold / self.dt * input_spikes)
            if training and self.teacher_mode == "nudged":
                teacher_spikes = teacher_neuron.step(target, self.dt)
                teacher_trace.step(self.threshold / self.dt * teacher_spikes)
            if training and self.teacher_mode == "hard":
                # Legacy hard-clamp baseline, kept for reproducing its failure.
                positive, negative = representation_neurons[-1].step(target, self.dt)
                activity_traces[-1].step(representation_neurons[-1].decode(positive, negative, self.dt))
                post_events[-1] = positive
                signed_counts[-1] += positive.astype(float) - negative.astype(float)
                representation_spikes += int(positive.sum() + negative.sum())
            states = [input_trace.value]
            for trace in activity_traces:
                states.append(trace.value)
            # Linear synaptic prediction CURRENT; only IF provides nonlinearity.
            predictions = []
            for i in range(len(self.weights)):
                predictions.append(states[i] @ self.weights[i] + self.biases[i])
            messages = []
            if training:
                for i in range(len(self.weights)):
                    if i == len(self.weights) - 1 and self.teacher_mode == "nudged":
                        # Actual output spikes vs independent teacher spikes.
                        error = teacher_trace.value - states[-1]
                    else:
                        error = states[i + 1] - predictions[i]
                    positive, negative = error_neurons[i].step(error, self.dt)
                    pulse = error_neurons[i].decode(positive, negative, self.dt)
                    error_traces[i].step(pulse)
                    messages.append(error_traces[i].value)
                    error_spikes += int(positive.sum() + negative.sum())
                    if t >= burn_in:
                        error_energy_sum += 0.5 * float(np.sum(error ** 2)) / batch
            currents = []
            hard_clamped = training and self.teacher_mode == "hard"
            active_layers = len(self.weights) - 1 if hard_clamped else len(self.weights)
            for i in range(active_layers):
                if training and i == len(self.weights) - 1:
                    # Teacher nudges current, but does not supply the post spikes.
                    current = predictions[i] + self.teacher_gain * messages[i]
                elif training:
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
                post_events[i] = positive
                signed_counts[i] += positive.astype(float) - negative.astype(float)
                representation_spikes += int(positive.sum() + negative.sum())
            if training:
                if t >= burn_in:
                    output_modulator_sum += error_traces[-1].value
                for i, rule in enumerate(plasticity):
                    pre = input_spikes if i == 0 else post_events[i - 1]
                    pre_with_bias = np.concatenate((pre, np.ones((batch, 1), dtype=bool)), axis=1)
                    rule.step(pre_with_bias, post_events[i])
                    if t >= burn_in:
                        # Mean over batch now, mean over sampled time below.
                        # step() subtracts gradients, so negate this weight increment.
                        update = rule.modulated_update(error_traces[i].value)
                        dw[i] -= update[:-1]
                        db[i] -= update[-1]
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
                "max_pending_thresholds": max_pending, "eligibility_bytes": eligibility_bytes,
                "output_spike_counts": signed_counts[-1],
                "mean_output_modulator": output_modulator_sum / (steps - burn_in) if training else None}
