"""One-pass PC experiment with hard spikes, delayed feedback and eligibility."""
import argparse

import numpy as np

from data import load_data, one_hot
from if_neuron import IFNeuron
from surrogate_pc import SurrogatePC, threshold_slope


class SynapticEligibility:
    """Track local prediction sensitivity to weights and bias, including reset."""

    def __init__(self, batch, inputs, outputs, threshold, alpha):
        self.threshold = threshold
        self.alpha = alpha
        # The final input is a constant 1 for the bias derivative.
        self.voltage = np.zeros((batch, inputs + 1, outputs))
        self.trace = np.zeros_like(self.voltage)
        self.gradient = np.zeros((inputs + 1, outputs))

    def accumulate(self, activity, slope, error):
        self.voltage[:, :-1] += activity[:, :, None]
        self.voltage[:, -1] += 1.0
        spike_sensitivity = self.voltage * slope[:, None, :]
        self.voltage -= self.threshold * spike_sensitivity
        self.trace += self.alpha * (spike_sensitivity - self.trace)
        self.gradient -= np.einsum("bj,bij->ij", error, self.trace)


FEEDBACK_MODES = ("tied", "frozen", "random")


class CausalPC(SurrogatePC):
    """One hidden layer. Feedback changes its next input charge during training."""

    def __init__(self, sizes, seed=42, feedback_gain=8.0, feedback_mode="tied"):
        if len(sizes) != 3:
            raise ValueError("CausalPC requires exactly one hidden layer")
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(f"unknown feedback mode: {feedback_mode}")
        super().__init__(sizes, seed)
        self.feedback_gain = feedback_gain
        self.fixed_feedback = None
        if feedback_mode == "frozen":
            self.fixed_feedback = self.weights[1].T.copy()
        elif feedback_mode == "random":
            # Match the initial norm of the incoming feedback for each hidden
            # neuron while drawing its direction independently of W2.
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            matrix = rng.standard_normal(self.weights[1].T.shape)
            initial_norms = np.linalg.norm(self.weights[1].T, axis=0)
            self.fixed_feedback = matrix / np.linalg.norm(matrix, axis=0) * initial_norms
        if self.fixed_feedback is not None:
            self.fixed_feedback.setflags(write=False)

    def feedback_weights(self):
        if self.fixed_feedback is None:
            return self.weights[1].T
        return self.fixed_feedback

    def loss_and_gradients(self, x, target):
        batch = len(x)
        encoder = IFNeuron(x.shape, self.threshold)
        hidden_shape = (batch, self.weights[0].shape[1])
        prediction = IFNeuron(hidden_shape, self.threshold)
        representation = IFNeuron(hidden_shape, self.threshold)
        output = IFNeuron(target.shape, self.threshold)
        hidden_error = np.zeros(hidden_shape)
        output_error = np.zeros_like(target)
        feedback = np.zeros(hidden_shape)
        traces = [
            SynapticEligibility(batch, *weight.shape, self.threshold, self.alpha)
            for weight in self.weights
        ]
        feedback_weights = self.feedback_weights()
        energy = 0.0
        for t in range(self.steps):
            inputs = encoder.step_charge(0.5 * x).astype(float)
            hidden_charge = inputs @ self.weights[0] + self.biases[0]
            hidden_slope = threshold_slope(prediction.voltage + hidden_charge - self.threshold)
            predicted_spikes = prediction.step_charge(hidden_charge)
            hidden_spikes = representation.step_charge(hidden_charge + feedback).astype(float)
            output_charge = hidden_spikes @ self.weights[1] + self.biases[1]
            output_slope = threshold_slope(output.voltage + output_charge - self.threshold)
            output_spikes = output.step_charge(output_charge).astype(float)
            teacher = target if t % 4 == 3 else 0.0
            hidden_error += self.alpha * (hidden_spikes - predicted_spikes - hidden_error)
            output_error += self.alpha * (teacher - output_spikes - output_error)
            traces[0].accumulate(inputs, hidden_slope, hidden_error)
            traces[1].accumulate(hidden_spikes, output_slope, output_error)
            energy += 0.5 * (np.sum(hidden_error ** 2) + np.sum(output_error ** 2))

            # Present-time estimate for future hidden activity. The feedback
            # influences only the next time bin, and is held fixed for learning.
            message = (output_error * output_slope) @ feedback_weights
            feedback = np.clip(self.feedback_gain * message - 0.25 * hidden_error, -0.5, 0.5)

        scale = batch * self.steps
        gradients = [trace.gradient / scale for trace in traces]
        return energy / scale, [g[:-1] for g in gradients], [g[-1] for g in gradients]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--feedback-gain", type=float, default=8.0)
    parser.add_argument("--feedback-mode", choices=FEEDBACK_MODES, default="tied")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs and learning rate must be positive and seed nonnegative")
    if not np.isfinite(args.feedback_gain) or args.feedback_gain < 0:
        parser.error("feedback gain must be finite and nonnegative")

    data = load_data()
    model = CausalPC((64, 32, 10), args.seed, args.feedback_gain, args.feedback_mode)
    target = one_hot(data.y_train)
    rng = np.random.default_rng(args.seed)
    initial_hidden = model.weights[0].copy()
    for epoch in range(args.epochs + 1):
        if epoch:
            order = rng.permutation(len(target))
            for start in range(0, len(order), 64):
                batch = order[start:start + 64]
                energy, dw, db = model.loss_and_gradients(data.x_train[batch], target[batch])
                if not np.isfinite(energy) or not all(np.isfinite(g).all() for g in (*dw, *db)):
                    raise FloatingPointError("non-finite causal PC update")
                model.step(dw, db, args.lr)
        if epoch % 5 == 0 or epoch == args.epochs:
            counts = model.forward(data.x_val)[-1].sum(axis=0)
            accuracy = np.mean(counts.argmax(axis=1) == data.y_val)
            silence = np.mean(counts.sum(axis=1) == 0)
            movement = np.linalg.norm(model.weights[0] - initial_hidden)
            print(f"epoch {epoch:2d} | val {accuracy:.2%} | silent {silence:.2%} "
                  f"| hidden weight change {movement:.4f}", flush=True)


if __name__ == "__main__":
    main()
