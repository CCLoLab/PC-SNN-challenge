"""Temporal PC experiment with hard IF predictions and surrogate derivatives.

Each PC state is a time series of activities in spike units. During training
only the hidden state is relaxed to fractional activities. Layer predictions
and the free classification pass always use binary spikes.

Unlike causal_pc.py, which runs forward in time once, this relaxes the whole
time window at once, so it is a comparison point and not the contest model.

    uv run python surrogate_pc.py --epochs 60 --lr 1.0 [--test]

Seed 42 reached 92.50% validation and 93.33% test (336/360); --seed 43 reached
90.28% validation.
"""
import argparse

import numpy as np

from if_neuron import IFNeuron
from mlp import MLP
from spike_trace import ErrorTrace


def threshold_slope(distance):
    return 0.5 / (1.0 + np.abs(distance) / 0.5) ** 2


class SurrogatePC(MLP):
    def __init__(self, sizes, seed=42, steps=32, relax_steps=8, step_size=0.4):
        super().__init__(sizes, seed)
        self.steps = steps
        self.relax_steps = relax_steps
        self.step_size = step_size
        self.threshold = 1.0
        self.alpha = ErrorTrace((1,), dt=1.0, tau=2.0).alpha

    def encode(self, x):
        encoder = IFNeuron(x.shape, self.threshold)
        return np.stack([encoder.step_charge(0.5 * x) for _ in range(self.steps)])

    def predict_layer(self, activity, weight, bias):
        charge = activity @ weight + bias
        spikes = np.empty_like(charge)
        slope = np.empty_like(charge)
        neuron = IFNeuron(charge.shape[1:], self.threshold)
        for t, current in enumerate(charge):
            distance = neuron.voltage + current - self.threshold
            # Smooth only the derivative; forward spikes and reset stay hard.
            slope[t] = threshold_slope(distance)
            spikes[t] = neuron.step_charge(current)
        return spikes, slope

    def forward(self, x):
        states = [self.encode(x)]
        for weight, bias in zip(self.weights, self.biases):
            spikes, _ = self.predict_layer(states[-1], weight, bias)
            states.append(spikes)
        return states

    def predict(self, x):
        return self.forward(x)[-1].sum(axis=0).argmax(axis=1)

    def trace(self, activity):
        filtered = np.empty_like(activity, dtype=np.float64)
        value = np.zeros(activity.shape[1:])
        for t, event in enumerate(activity):
            value += self.alpha * (event - value)
            filtered[t] = value
        return filtered

    def trace_adjoint(self, error):
        """Map a trace error back to the pulse bin that contributed to it."""
        message = np.empty_like(error)
        carry = np.zeros(error.shape[1:])
        for t in reversed(range(len(error))):
            carry = error[t] + (1.0 - self.alpha) * carry
            message[t] = self.alpha * carry
        return message

    def charge_message(self, spike_message, slope):
        """Transpose the within-layer temporal Jacobian, including soft reset."""
        message = np.empty_like(spike_message)
        carry = np.zeros(spike_message.shape[1:])
        for t in reversed(range(len(spike_message))):
            carry = (slope[t] * spike_message[t]
                     + (1.0 - self.threshold * slope[t]) * carry)
            message[t] = carry
        return message

    def layer_messages(self, states):
        own_errors = []
        charge_messages = []
        energy = 0.0
        for activity, state, weight, bias in zip(states, states[1:], self.weights, self.biases):
            spikes, slope = self.predict_layer(activity, weight, bias)
            error = self.trace(state - spikes)
            pulse_message = self.trace_adjoint(error)
            own_errors.append(pulse_message)
            charge_messages.append(self.charge_message(pulse_message, slope))
            energy += 0.5 * np.sum(error ** 2)
        return own_errors, charge_messages, energy / (self.steps * states[0].shape[1])

    def infer(self, x, target):
        states = self.forward(x)
        # One-hot target class emits every four bins during the teaching window.
        states[-1] = np.zeros_like(states[-1])
        states[-1][3::4] = target
        energies = []
        for _ in range(self.relax_steps):
            own, messages, energy = self.layer_messages(states)
            energies.append(energy)
            gradients = []
            for layer in range(1, len(states) - 1):
                feedback = messages[layer] @ self.weights[layer].T
                gradients.append(own[layer - 1] - feedback)
            for state, gradient in zip(states[1:-1], gradients):
                state -= self.step_size * gradient
                np.clip(state, 0.0, 1.0, out=state)
        return states, energies

    def loss_and_gradients(self, x, target):
        states, _ = self.infer(x, target)
        _, messages, energy = self.layer_messages(states)
        normalizer = self.steps * len(x)
        dw, db = [], []
        for activity, message in zip(states, messages):
            presynaptic = activity.reshape(-1, activity.shape[-1])
            postsynaptic = message.reshape(-1, message.shape[-1])
            dw.append(-(presynaptic.T @ postsynaptic) / normalizer)
            db.append(-postsynaptic.sum(axis=0) / normalizer)
        return energy, dw, db


def main():
    from data import load_data, one_hot

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42, help="Model initialization and batch order")
    parser.add_argument("--test", action="store_true", help="Evaluate the final model on the held-out split")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    data = load_data()
    model = SurrogatePC((64, 32, 10), seed=args.seed)
    targets = one_hot(data.y_train)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs + 1):
        energies = []
        if epoch:
            order = rng.permutation(len(targets))
            for start in range(0, len(order), 64):
                batch = order[start:start + 64]
                energy, dw, db = model.loss_and_gradients(data.x_train[batch], targets[batch])
                if not np.isfinite(energy) or not all(np.isfinite(g).all() for g in (*dw, *db)):
                    raise FloatingPointError("non-finite surrogate PC update")
                model.step(dw, db, lr=args.lr)
                energies.append(energy)
        spikes = model.forward(data.x_val)[-1]
        counts = spikes.sum(axis=0)
        accuracy = np.mean(counts.argmax(axis=1) == data.y_val)
        silence = np.mean(counts.sum(axis=1) == 0)
        energy_text = f" | PC energy {np.mean(energies):.4f}" if energies else ""
        print(f"epoch {epoch:2d} | val accuracy {accuracy:.2%} | silent {silence:.2%}{energy_text}",
              flush=True)

    if args.test:
        correct = np.count_nonzero(model.predict(data.x_test) == data.y_test)
        print(f"final test accuracy {correct / len(data.y_test):.2%} ({correct}/{len(data.y_test)})")


if __name__ == "__main__":
    main()
