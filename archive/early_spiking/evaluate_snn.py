"""Evaluate frozen weights as a real feedforward IF network.

Example: uv run python evaluate_snn.py
Changing thresholds/steps is a validation experiment, not test-set tuning.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from data import load_data
from feedforward_snn import FeedforwardSNN
from mlp import MLP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("artifacts/spiking_pc_trace/weights.npz"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, default=Path("artifacts/feedforward_snn"))
    args = parser.parse_args()
    if args.steps < 1 or args.dt <= 0 or not np.isfinite(args.dt) or args.threshold <= 0 or not np.isfinite(args.threshold):
        parser.error("steps, dt and threshold must be positive")
    # Training metadata fixes activation and data seed. Never guess a tanh model is ReLU.
    metadata = json.loads(args.checkpoint.with_name("metrics.json").read_text(encoding="utf-8"))
    if metadata.get("activation") != "relu":
        parser.error("checkpoint metadata must explicitly declare activation=relu")
    seed = metadata["config"]["seed"]
    with np.load(args.checkpoint, allow_pickle=False) as archive:
        state = dict(archive)
    sizes = tuple(metadata["architecture"])
    analog = MLP(sizes, seed=seed)
    analog.load_state_dict(state)
    snn = FeedforwardSNN(analog.weights, analog.biases, args.dt, args.threshold)
    data = load_data(seed)
    # Require the saved split, rather than silently trusting a changed splitter.
    with np.load(args.checkpoint.with_name("split_indices.npz"), allow_pickle=False) as split:
        np.testing.assert_array_equal(data.train_indices, split["train"])
        np.testing.assert_array_equal(data.val_indices, split["val"])
        np.testing.assert_array_equal(data.test_indices, split["test"])
    x = data.x_val if args.split == "val" else data.x_test
    labels = data.y_val if args.split == "val" else data.y_test
    analog_scores = analog.forward(x)[-1]
    start = perf_counter()
    result = snn.run(x, args.steps)
    elapsed = perf_counter() - start
    analog_prediction = analog_scores.argmax(axis=1)
    silent = (result.output_positive_counts + result.output_negative_counts).sum(axis=1) == 0
    tied = np.sum(result.scores == result.scores.max(axis=1, keepdims=True), axis=1) > 1
    metrics = {
        "checkpoint": str(args.checkpoint.resolve()), "split": args.split,
        "samples": len(labels), "steps": args.steps, "dt": args.dt,
        "duration": args.steps * args.dt, "threshold": args.threshold,
        "architecture": sizes, "readout": "signed_output_if_counts",
        "analog_accuracy": float(np.mean(analog_prediction == labels)),
        "spiking_accuracy": float(np.mean(result.predictions == labels)),
        "prediction_agreement": float(np.mean(result.predictions == analog_prediction)),
        "mean_absolute_score_error": float(np.mean(np.abs(result.scores - analog_scores))),
        "silent_output_samples": int(silent.sum()), "tied_output_samples": int(tied.sum()),
        "max_pending_thresholds": result.max_pending_thresholds,
        "population_order": "input, hidden layers, output positive, output negative",
        "simulation_seconds": elapsed,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.split}_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    counts = {"input": result.input_counts,
              "output_positive": result.output_positive_counts,
              "output_negative": result.output_negative_counts}
    for i, count in enumerate(result.hidden_counts):
        counts[f"hidden_{i}"] = count
    np.savez(args.output / f"{args.split}_spikes.npz", **counts)
    np.savez(args.output / f"{args.split}_predictions.npz", labels=labels,
             spiking_scores=result.scores, analog_scores=analog_scores,
             predictions=result.predictions)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
