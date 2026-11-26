"""Prepare contest inputs and run the NumPy reference from those inputs."""
import argparse
from pathlib import Path

import numpy as np

from causal_pc import CausalPC, SynapticEligibility
from data import load_data, one_hot
from if_neuron import IFNeuron
from surrogate_pc import threshold_slope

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
    trace = SynapticEligibility(1, 2, 2, model.threshold, model.alpha)
    neuron = IFNeuron((1, 2), model.threshold)
    spike_history, voltage_history, eligibility_history = [], [], []
    for a, e, q in zip(pre, error, charge):
        slope = threshold_slope(neuron.voltage + q - model.threshold)
        spike_history.append(neuron.step_charge(q[None, :])[0].copy())
        trace.accumulate(a[None, :], slope, e[None, :])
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
             small_energy=energy, small_counts=model.forward(small_x)[-1].sum(axis=0),
             **initial, **updated)


def prepare(output):
    data = load_data()
    rng = np.random.default_rng(42)
    order = np.stack([rng.permutation(len(data.y_train)) for _ in range(EPOCHS)])
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "inputs.npz", x_train=data.x_train, y_train=data.y_train,
             x_val=data.x_val, y_val=data.y_val, epoch_order=order, **make_model().state_dict())
    make_checks(output / "check.npz")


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

