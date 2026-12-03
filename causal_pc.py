"""Causal predictive-coding SNN: the reference for the 12/3 speed contest.

One hidden layer of integrate-and-fire (IF) neurons. Training runs every
batch once through time; nothing looks back at earlier steps. The formulas,
with the same names, are in docs/causal_pc_math.md.

Per time step during training:
  1. Input IF neurons turn pixels into spikes.
  2. Hidden *prediction* neurons get the input charge. Hidden
     *representation* neurons get the same charge plus last step's feedback.
  3. Output neurons read the representation spikes.
  4. Errors are low-passed differences: representation - prediction for the
     hidden layer, teacher - output for the output layer.
  5. Each synapse keeps an eligibility trace; weight gradient = -error x trace.
  6. Output error is sent back through W1^T as next step's hidden feedback.
After 32 steps the batch's summed gradient updates the weights once (SGD).
"""
import argparse

import numpy as np

THRESHOLD = 1.0           # every IF neuron fires at voltage >= 1
STEPS = 32                # time steps per sample
ALPHA = 1 - np.exp(-0.5)  # error/eligibility low-pass, time constant 2 steps
INPUT_GAIN = 0.5          # input neurons receive 0.5 * pixel per step
TEACHER_EVERY = 4         # the correct class spikes at t = 3, 7, ..., 31
FEEDBACK_LEAK = 0.25      # feedback also pulls the representation toward the prediction
FEEDBACK_CLIP = 0.5       # feedback charge is limited to [-0.5, 0.5]
FEEDBACK_MODES = ("tied", "frozen", "random")


def surrogate_slope(u):
    """Stand-in for d(spike)/d(voltage) at the pre-reset voltage u."""
    return 0.5 / (1.0 + np.abs(u - THRESHOLD) / 0.5) ** 2


class IF:
    """A population of non-leaky IF neurons with soft reset."""

    def __init__(self, shape):
        self.voltage = np.zeros(shape)

    def step(self, charge):
        """Add charge, fire where voltage >= threshold, subtract threshold.

        Returns the pre-reset voltage (for the surrogate slope) and the spikes.
        """
        u = self.voltage + charge                  # u_t = v_t + q_t
        spikes = (u >= THRESHOLD).astype(float)    # s_t = 1[u_t >= theta]
        self.voltage = u - THRESHOLD * spikes      # v_{t+1} = u_t - theta s_t
        return u, spikes


class Eligibility:
    """How each weight of one layer moves that layer's predicted-spike trace.

    Per synapse w, in the symbols of docs/causal_pc_math.md section 3:
      voltage  p_t = dv_t/dw, the weight's effect on the voltage, carried over
               steps; it holds d_t = du_t/dw while a step adds its input
      spike    k_t = g_t d_t, the weight's effect on this step's spike
      trace    lambda_t = dz_t/dw, the eligibility trace: k low-passed like the error
    The bias counts as one more input that is always 1, so arrays have
    n_in + 1 rows; the last row belongs to the bias.
    """

    def __init__(self, batch, n_in, n_out):
        self.voltage = np.zeros((batch, n_in + 1, n_out))  # p_0 = 0
        self.trace = np.zeros_like(self.voltage)            # lambda = 0 before step 0
        self.gradient = np.zeros((n_in + 1, n_out))         # -sum over samples and steps of e lambda

    def update(self, pre_spikes, slope, error):
        pre = np.concatenate([pre_spikes, np.ones((len(pre_spikes), 1))], axis=1)  # a_t
        self.voltage += pre[:, :, None]              # d_t = p_t + a_t
        spike = self.voltage * slope[:, None, :]     # k_t = g_t d_t (chain rule through the surrogate)
        self.voltage -= THRESHOLD * spike            # p_{t+1} = d_t - theta k_t (the reset)
        self.trace += ALPHA * (spike - self.trace)   # lambda_t = (1 - alpha) lambda_{t-1} + alpha k_t
        self.gradient -= np.einsum("nj,nij->ij", error, self.trace)  # -= sum_n e_t lambda_t


class CausalPC:
    def __init__(self, sizes, seed=42, feedback_gain=8.0, feedback_mode="tied"):
        if len(sizes) != 3:
            raise ValueError("CausalPC has exactly one hidden layer: (inputs, hidden, outputs)")
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(f"unknown feedback mode: {feedback_mode}")
        # Xavier uniform weights, zero biases (same draws as mlp.MLP).
        rng = np.random.default_rng(seed)
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-bound, bound, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.feedback_gain = feedback_gain

        # "tied" sends feedback through the current W1^T. The other modes
        # replace it with a fixed matrix to test weight transport.
        self.fixed_feedback = None
        if feedback_mode == "frozen":
            self.fixed_feedback = self.weights[1].T.copy()
        elif feedback_mode == "random":
            # Random direction, same initial norm per hidden neuron as W1^T.
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            matrix = rng.standard_normal(self.weights[1].T.shape)
            norms = np.linalg.norm(self.weights[1].T, axis=0)
            self.fixed_feedback = matrix / np.linalg.norm(matrix, axis=0) * norms

    def feedback_weights(self):
        return self.weights[1].T if self.fixed_feedback is None else self.fixed_feedback

    def loss_and_gradients(self, x, target):
        """Run one batch through time. Returns PC energy and weight/bias gradients."""
        (w0, w1), (b0, b1) = self.weights, self.biases
        n, hidden = len(x), w0.shape[1]
        encoder = IF(x.shape)
        prediction = IF((n, hidden))
        representation = IF((n, hidden))
        output = IF(target.shape)
        hidden_error = np.zeros((n, hidden))
        output_error = np.zeros(target.shape)
        feedback = np.zeros((n, hidden))
        eligibility = [Eligibility(n, *w0.shape), Eligibility(n, *w1.shape)]
        back = self.feedback_weights()
        energy = 0.0

        # Symbols as in docs/causal_pc_math.md, except that the weights keep the
        # code's names: W0 (input to hidden) and W1 (hidden to output) are the
        # math notes' W_1 and W_2.
        for t in range(STEPS):
            _, inputs = encoder.step(INPUT_GAIN * x)                    # a_t
            hidden_charge = inputs @ w0 + b0                            # q^h_t = a_t W0 + b0
            u_prediction, predicted = prediction.step(hidden_charge)    # hat h_t
            _, hidden_spikes = representation.step(hidden_charge + feedback)  # h_t, charge q^h_t + f_t
            u_output, output_spikes = output.step(hidden_spikes @ w1 + b1)    # hat y_t, charge q^y_t
            teacher = target if t % TEACHER_EVERY == TEACHER_EVERY - 1 else 0.0  # y_t

            # e^h_t = (1 - alpha) e^h_{t-1} + alpha (h_t - hat h_t)
            # e^y_t = (1 - alpha) e^y_{t-1} + alpha (y_t - hat y_t)
            hidden_error += ALPHA * (hidden_spikes - predicted - hidden_error)
            output_error += ALPHA * (teacher - output_spikes - output_error)
            energy += 0.5 * (np.sum(hidden_error ** 2) + np.sum(output_error ** 2))  # E

            # lambda of W0 from a_t, g^h_t (prediction voltage) and e^h_t;
            # lambda of W1 from h_t, g^y_t and e^y_t.
            output_slope = surrogate_slope(u_output)                    # g^y_t
            eligibility[0].update(inputs, surrogate_slope(u_prediction), hidden_error)
            eligibility[1].update(hidden_spikes, output_slope, output_error)

            # Feedback for the next step only; learning treats it as given.
            # f_{t+1} = clip(gamma (e^y_t * g^y_t) W1^T - 0.25 e^h_t, -0.5, 0.5)
            message = (output_error * output_slope) @ back
            feedback = np.clip(self.feedback_gain * message - FEEDBACK_LEAK * hidden_error,
                               -FEEDBACK_CLIP, FEEDBACK_CLIP)

        scale = n * STEPS
        dw = [e.gradient[:-1] / scale for e in eligibility]  # G = -(1/NT) sum e lambda
        db = [e.gradient[-1] / scale for e in eligibility]
        return energy / scale, dw, db

    def step(self, dw, db, lr):
        for weight, bias, g_w, g_b in zip(self.weights, self.biases, dw, db):
            weight -= lr * g_w
            bias -= lr * g_b

    def spike_counts(self, x):
        """Free inference: no teacher, no feedback. Output spike counts over 32 steps."""
        layers = [IF(x.shape)] + [IF((len(x), len(b))) for b in self.biases]
        counts = np.zeros((len(x), len(self.biases[-1])))
        for _ in range(STEPS):
            _, spikes = layers[0].step(INPUT_GAIN * x)
            for neurons, weight, bias in zip(layers[1:], self.weights, self.biases):
                _, spikes = neurons.step(spikes @ weight + bias)
            counts += spikes
        return counts

    def predict(self, x):
        """Class with the most output spikes; ties (and silence) go to the smallest index."""
        return self.spike_counts(x).argmax(axis=1)

    def state_dict(self):
        return {**{f"weight_{i}": w.copy() for i, w in enumerate(self.weights)},
                **{f"bias_{i}": b.copy() for i, b in enumerate(self.biases)}}

    def load_state_dict(self, state):
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            weight[...] = state[f"weight_{i}"]
            bias[...] = state[f"bias_{i}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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

    from data import load_data, one_hot  # only the command line needs scikit-learn's digits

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
            counts = model.spike_counts(data.x_val)
            accuracy = np.mean(counts.argmax(axis=1) == data.y_val)
            silence = np.mean(counts.sum(axis=1) == 0)
            movement = np.linalg.norm(model.weights[0] - initial_hidden)
            print(f"epoch {epoch:2d} | val {accuracy:.2%} | silent {silence:.2%} "
                  f"| hidden weight change {movement:.4f}", flush=True)


if __name__ == "__main__":
    main()
