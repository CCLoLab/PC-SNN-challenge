"""Prepare contest inputs and run the NumPy reference from those inputs."""
import argparse
from pathlib import Path

import numpy as np

from causal_pc import IF, CausalPC, Eligibility, surrogate_slope
from data import load_data, one_hot

EPOCHS = 100
BATCH_SIZE = 64
GAIN = 8.0
LEARNING_RATE = 1.0


def make_model(sizes=(64, 32, 10)):
    return CausalPC(sizes, seed=42, feedback_gain=GAIN)


def make_checks(path):
    # Pair these voltage probes with known pre- and postsynaptic activities.
    # All pre-reset voltages in the probe stay clear of the exact threshold.
    pre = np.array([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])
    error = np.array([[0., 0.], [0.2, -0.15], [-0.12, 0.1], [0.04, -0.08]])
    charge = np.array([[0.48, 0.22], [0.64, 0.45], [0.38, 0.51], [-0.20, 0.24]])
    model = make_model((3, 2, 2))
    trace = Eligibility(1, 2, 2)
    neuron = IF((1, 2))
    spike_history, voltage_history, eligibility_history = [], [], []
    for a, e, q in zip(pre, error, charge):
        u, spikes = neuron.step(q[None, :])
        trace.update(a[None, :], surrogate_slope(u), e[None, :])
        spike_history.append(spikes[0].astype(bool))
        voltage_history.append(neuron.voltage[0].copy())
        eligibility_history.append(trace.trace[0].copy())

    small_x = np.array([[1., 0.625, 0.25], [0.3125, 0.875, 0.75], [0.8125, 0.1875, 1.]])
    small_y = np.array([0, 1, 1])
    initial = model.state_dict()
    target = np.eye(2)[small_y]
    energy, dw, db = model.loss_and_gradients(small_x, target)
    model.step(dw, db, LEARNING_RATE)
    updated = {f"updated_{key}": value for key, value in model.state_dict().items()}
    np.savez(path, pre=pre, error=error, charge=charge,
             spikes=spike_history, voltage=voltage_history, eligibility=eligibility_history,
             gradient_sum=trace.gradient, small_x=small_x, small_y=small_y,
             small_energy=energy, small_counts=model.spike_counts(small_x),
             **initial, **updated)


def save_text(path, arrays):
    """Write arrays as plain text, readable from any language with scanf.

    Each array is a header line `name dim1 dim2 ...` (just `name` for a
    scalar), then its values, one row of the last axis per line. Floats use
    the shortest form that reads back to the same double; integers and
    booleans are written as integers.
    """
    with open(path, "w", encoding="ascii") as out:
        for name, value in arrays.items():
            value = np.asarray(value)
            out.write(" ".join([name, *map(str, value.shape)]) + "\n")
            rows = value.reshape(-1, value.shape[-1]) if value.ndim else value.reshape(1, 1)
            write = repr if value.dtype.kind == "f" else (lambda v: str(int(v)))
            for row in rows.tolist():
                out.write(" ".join(map(write, row)) + "\n")


def load_text(path):
    """Read the format of save_text. A block whose values are all integers becomes int64."""
    with open(path, encoding="ascii") as source:
        lines = [line.split() for line in source if line.strip()]
    arrays, i = {}, 0
    while i < len(lines):
        name, *dims = lines[i]
        if not name.isidentifier():
            raise ValueError(f"line {i + 1}: expected 'name dim1 dim2 ...', got {' '.join(lines[i])!r}")
        shape = tuple(int(d) for d in dims)
        count, values, i = int(np.prod(shape)), [], i + 1
        while len(values) < count and i < len(lines):
            values += lines[i]
            i += 1
        if len(values) != count:
            raise ValueError(f"{name}: expected {count} values for shape {shape}, got {len(values)}")
        integer = all(v.lstrip("+-").isdigit() for v in values)
        arrays[name] = np.array([int(v) for v in values] if integer else [float(v) for v in values],
                                dtype=np.int64 if integer else np.float64).reshape(shape)
    return arrays


def prepare(output):
    data = load_data()
    rng = np.random.default_rng(42)
    order = np.stack([rng.permutation(len(data.y_train)) for _ in range(EPOCHS)])
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "inputs.npz", x_train=data.x_train, y_train=data.y_train,
             x_val=data.x_val, y_val=data.y_val, epoch_order=order, **make_model().state_dict())
    make_checks(output / "check.npz")
    for name in ("inputs", "check"):  # the same arrays as plain text
        with np.load(output / f"{name}.npz") as arrays:
            save_text(output / f"{name}.txt", {key: arrays[key] for key in arrays.files})


def run(source, output):
    model = make_model()
    with np.load(source, allow_pickle=False) as arrays:
        model.load_state_dict(arrays)
        x_train = arrays["x_train"]
        targets = one_hot(arrays["y_train"])
        x_val = arrays["x_val"]
        y_val = arrays["y_val"]
        orders = arrays["epoch_order"]
    if orders.shape != (EPOCHS, len(x_train)):
        raise ValueError(f"epoch_order must contain all {EPOCHS} epochs; use the current inputs.npz")
    # The score is assessed after the full schedule, even if a model would
    # already clear the accuracy threshold at an earlier epoch.
    for order in orders:
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            _, dw, db = model.loss_and_gradients(x_train[indices], targets[indices])
            model.step(dw, db, LEARNING_RATE)
    final_state = model.state_dict()
    if any(not np.isfinite(value).all() for value in final_state.values()):
        raise FloatingPointError("non-finite final weights")
    predictions = model.predict(x_val)
    np.savez(output, **final_state, predictions=predictions)
    correct = np.count_nonzero(predictions == y_val)
    print(f"Validation: {correct}/{len(y_val)} ({correct / len(y_val):.2%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    ref = commands.add_parser("run")
    ref.add_argument("input", type=Path)
    ref.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        run(args.input, args.output)


if __name__ == "__main__":
    main()

