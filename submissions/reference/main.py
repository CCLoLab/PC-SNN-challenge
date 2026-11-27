"""Reference submission: the repo's NumPy reference in the submission format.

    python main.py check CHECK_NPZ CHECK_OUT_NPZ
    python main.py run INPUTS_NPZ RESULT_NPZ

Both commands use the same CausalPC code, as the rules require.
"""
import sys
from pathlib import Path

import numpy as np

# Only the reference may do this: import causal_pc.py from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causal_pc import IF, CausalPC, Eligibility, surrogate_slope  # noqa: E402

GAIN = 8.0
LEARNING_RATE = 1.0
BATCH_SIZE = 64


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def model_from(params):
    """CausalPC with the given weight_0, bias_0, weight_1, bias_1."""
    w0, w1 = params["weight_0"], params["weight_1"]
    model = CausalPC((w0.shape[0], w0.shape[1], w1.shape[1]), feedback_gain=GAIN)
    model.load_state_dict(params)
    return model


def check(source, output):
    case = load(source)

    # Four steps of one IF pair and one eligibility trace, from zero state.
    neuron, trace = IF((1, 2)), Eligibility(1, 2, 2)
    spikes, voltage, eligibility = [], [], []
    for pre, error, charge in zip(case["pre"], case["error"], case["charge"]):
        u, fired = neuron.step(charge[None, :])
        trace.update(pre[None, :], surrogate_slope(u), error[None, :])
        spikes.append(fired[0])
        voltage.append(neuron.voltage[0].copy())
        eligibility.append(trace.trace[0].copy())

    # One SGD step of the small network on three samples, then free inference.
    model = model_from(case)
    target = np.eye(model.weights[-1].shape[1])[case["small_y"]]
    energy, dw, db = model.loss_and_gradients(case["small_x"], target)
    model.step(dw, db, LEARNING_RATE)

    np.savez(output, spikes=np.array(spikes), voltage=np.array(voltage),
             eligibility=np.array(eligibility), gradient_sum=trace.gradient,
             small_energy=energy, small_counts=model.spike_counts(case["small_x"]),
             **{f"updated_{key}": value for key, value in model.state_dict().items()})


def run(source, output):
    data = load(source)
    model = model_from(data)
    target = np.eye(10)[data["y_train"]]
    for order in data["epoch_order"]:  # 100 epochs, 17 batches each
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            _, dw, db = model.loss_and_gradients(data["x_train"][batch], target[batch])
            model.step(dw, db, LEARNING_RATE)
    np.savez(output, **model.state_dict(), predictions=model.predict(data["x_val"]))


if __name__ == "__main__":
    command, source, output = sys.argv[1:]
    {"check": check, "run": run}[command](source, output)
