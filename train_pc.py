"""Train continuous PC on digits: uv run python train_pc.py

Same data, initial weights, batches and checkpoint rule as train_mlp.py, so
the two runs compare directly. train_loss / val_loss are the feedforward
task loss; mean_pc_energy is the energy left after inference while training,
a different quantity. inference_energy.csv traces the energy step by step on
one training batch before any learning, to check that inference settles.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from data import load_data, one_hot
from pc import PC
from train_mlp import evaluate, save_plot


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, nargs="+", default=[32])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--inference-steps", type=int, default=30)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pc"))
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.inference_steps < 1
            or any(n < 1 for n in args.hidden) or not np.isfinite(args.lr)
            or args.lr <= 0 or not np.isfinite(args.dt) or args.dt <= 0):
        parser.error("counts, sizes, learning rate and dt must be positive")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("seed must be in [0, 2**32)")

    data = load_data(args.seed)
    sizes = (64, *args.hidden, 10)
    model = PC(sizes, args.seed, args.inference_steps, args.dt)
    initial_state = model.state_dict()
    target = one_hot(data.y_train)
    rng = np.random.default_rng(args.seed)
    best_state = model.state_dict()
    best_val_loss, best_epoch = float("inf"), 0
    history = []
    # Fixed TRAINING batch for an illustrative inference energy trace.
    # Capture before training so this does not depend on checkpoint selection.
    _, inference_energy = model.infer(data.x_train[:args.batch_size], target[:args.batch_size])
    start = perf_counter()
    print(f"{type(model).__name__} {sizes}; steps={args.inference_steps}, dt={args.dt}; "
          f"train/val/test={len(data.y_train)}/{len(data.y_val)}/{len(data.y_test)}")
    for epoch in range(args.epochs + 1):
        energy_total = 0.0
        if epoch:
            order = rng.permutation(len(data.x_train))
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                energy, dw, db = model.loss_and_gradients(data.x_train[indices], target[indices])
                if not all(np.isfinite(g).all() for g in (*dw, *db)):
                    raise FloatingPointError("Non-finite PC gradient; reduce dt or lr")
                energy_total += energy * len(indices)
                # Weights are updated once, only AFTER state inference finishes.
                model.step(dw, db, args.lr)
        # Evaluate with feedforward predictions only, NEVER clamp validation labels.
        train = evaluate(model, data.x_train, data.y_train)
        val = evaluate(model, data.x_val, data.y_val)
        if not all(np.isfinite(v) for v in (*train.values(), *val.values())):
            raise FloatingPointError("Non-finite evaluation; reduce dt or lr")
        history.append({"epoch": epoch, "elapsed_seconds": perf_counter() - start,
                        "train_loss": train["loss"], "train_accuracy": train["accuracy"],
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                        "mean_pc_energy": energy_total / len(data.x_train) if epoch else ""})
        if val["loss"] < best_val_loss:
            best_val_loss, best_epoch = val["loss"], epoch
            best_state = model.state_dict()
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d} | task loss {train['loss']:.4f} | "
                  f"train {train['accuracy']:.2%} | val {val['accuracy']:.2%}")
    training_seconds = perf_counter() - start
    model.load_state_dict(best_state)
    test = evaluate(model, data.x_test, data.y_test)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (args.output / "inference_energy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "initial_training_batch_energy"])
        writer.writerows(enumerate(inference_energy))
    np.savez(args.output / "initial_weights.npz", **initial_state)
    np.savez(args.output / "weights.npz", **best_state)
    np.savez(args.output / "split_indices.npz", train=data.train_indices,
             val=data.val_indices, test=data.test_indices)
    metrics = {"config": {**vars(args), "output": str(args.output)},
               "method": "hard_clamped_continuous_pc", "activation": "relu",
               "architecture": sizes, "dtype": "float64",
               "evaluation_loss": "mean_half_squared_error",
               "best_epoch": best_epoch, "best_val_loss": best_val_loss,
               "test": test, "training_seconds": training_seconds,
               "numpy_version": np.__version__}
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_plot(history, args.output / "learning_curve.png")
    print(f"Best epoch {best_epoch}; test {test['accuracy']:.2%}; "
          f"training loop {training_seconds:.3f}s")
    print(f"Artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
