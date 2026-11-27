"""Train the backprop MLP baseline on digits: uv run python train_mlp.py

Mini-batch SGD. The checkpoint with the lowest validation loss is kept, and
the test split is scored once at the end (never tune on it). Writes
history.csv (including epoch 0), learning_curve.png, initial_weights.npz,
weights.npz, split_indices.npz and metrics.json to --output.
training_seconds covers the training loop and its train/val evaluations only;
it is not the contest's cold-start timer.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from data import load_data, one_hot
from mlp import MLP


def evaluate(model, x, labels):
    output = model.forward(x)[-1]
    error = output - one_hot(labels)
    return {
        "loss": float(0.5 * np.mean(np.sum(error ** 2, axis=1))),
        "accuracy": float(np.mean(output.argmax(axis=1) == labels)),
    }


def save_plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]
    for split in ("train", "val"):
        axes[0].plot(epochs, [row[f"{split}_loss"] for row in history], label=split)
        axes[1].plot(epochs, [row[f"{split}_accuracy"] for row in history], label=split)
    axes[0].set_ylabel("Mean half squared error (sum over classes)")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, nargs="+", default=[32])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/mlp"))
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or any(n < 1 for n in args.hidden)
            or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("epochs, batch size, hidden sizes and learning rate must be positive")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("seed must be in [0, 2**32)")

    data = load_data(args.seed)
    sizes = (64, *args.hidden, 10)
    model = MLP(sizes, args.seed)
    initial_state = model.state_dict()
    target = one_hot(data.y_train)
    # Separate generator: shuffling does not depend on initialization draw count.
    rng = np.random.default_rng(args.seed)
    best_state = model.state_dict()
    history = []
    best_epoch = 0
    best_val_loss = float("inf")
    start = perf_counter()
    print(f"MLP {sizes}; train/val/test = "
          f"{len(data.y_train)}/{len(data.y_val)}/{len(data.y_test)}")
    for epoch in range(args.epochs + 1):
        if epoch > 0:
            order = rng.permutation(len(data.x_train))
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                loss, dw, db = model.loss_and_gradients(data.x_train[indices], target[indices])
                if not np.isfinite(loss) or not all(
                    np.isfinite(g).all() for g in (*dw, *db)
                ):
                    raise FloatingPointError("Non-finite loss/gradient; try a smaller learning rate")
                model.step(dw, db, args.lr)
        train = evaluate(model, data.x_train, data.y_train)
        val = evaluate(model, data.x_val, data.y_val)
        if not all(np.isfinite(v) for v in (*train.values(), *val.values())):
            raise FloatingPointError("Non-finite evaluation; try a smaller learning rate")
        elapsed = perf_counter() - start
        history.append({"epoch": epoch, "elapsed_seconds": elapsed,
                        "train_loss": train["loss"], "train_accuracy": train["accuracy"],
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"]})
        if val["loss"] < best_val_loss:
            best_val_loss, best_epoch = val["loss"], epoch
            best_state = model.state_dict()
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d} | loss {train['loss']:.4f} | "
                  f"train {train['accuracy']:.2%} | val {val['accuracy']:.2%}")
    training_seconds = perf_counter() - start
    model.load_state_dict(best_state)
    # Select by validation loss only. Evaluate the held-out test split once.
    test = evaluate(model, data.x_test, data.y_test)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    np.savez(args.output / "initial_weights.npz", **initial_state)
    np.savez(args.output / "weights.npz", **best_state)
    np.savez(args.output / "split_indices.npz", train=data.train_indices,
             val=data.val_indices, test=data.test_indices)
    metrics = {"config": {**vars(args), "output": str(args.output)},
               "architecture": sizes, "dtype": "float64", "loss": "mean_half_squared_error",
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
