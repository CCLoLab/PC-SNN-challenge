"""Native IF/trace PC-inspired learning from random initialization.

uv run python train_all_spiking.py
Validation uses native IF inference, never analog MLP predictions.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from all_spiking_pc import AllSpikingPC
from stdp_pc import STDPPC
from data import load_data, one_hot
from feedforward_snn import FeedforwardSNN


def evaluate(model, x, labels, steps):
    result = model.simulate(x, steps=steps)
    target = one_hot(labels)
    return {"loss": float(0.5 * np.mean(np.sum((result["scores"] - target)**2, axis=1))),
            "accuracy": float(np.mean(result["scores"].argmax(axis=1) == labels))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdp", action="store_true", help="IF-only, error-modulated pair STDP")
    parser.add_argument("--teacher-mode", choices=("hard", "nudged"), default="nudged")
    parser.add_argument("--teacher-gain", type=float, default=0.5)
    parser.add_argument("--validation-only", action="store_true", help="Do not evaluate the test split")
    parser.add_argument("--tau-pre", type=float, default=0.02)
    parser.add_argument("--tau-post", type=float, default=0.02)
    parser.add_argument("--tau-eligibility", type=float, default=0.1)
    parser.add_argument("--a-plus", type=float, default=1.0)
    parser.add_argument("--a-minus", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--burn-in", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=400)
    parser.add_argument("--hidden", type=int, nargs="+", default=[32])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--activity-tau", type=float, default=0.1)
    parser.add_argument("--error-tau", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.output is None:
        if args.stdp:
            args.output = Path("artifacts/stdp_pc_nudged" if args.teacher_mode == "nudged" else "artifacts/stdp_pc")
        else:
            args.output = Path("artifacts/all_spiking_pc")
    if (args.epochs < 1 or args.steps < 1 or args.eval_steps < 1 or args.batch_size < 1
            or not 0 <= args.burn_in < args.steps or any(n < 1 for n in args.hidden)
            or not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**32):
        parser.error("invalid counts, learning rate or seed")
    sizes = (64, *args.hidden, 10)
    try:
        if args.stdp:
            model = STDPPC(sizes, args.seed, args.dt, args.threshold,
                           args.activity_tau, args.error_tau, args.tau_pre, args.tau_post,
                           args.tau_eligibility, args.a_plus, args.a_minus,
                           args.teacher_mode, args.teacher_gain)
        else:
            model = AllSpikingPC(sizes, args.seed, args.dt, args.threshold,
                                 args.activity_tau, args.error_tau)
    except ValueError as exc:
        parser.error(str(exc))
    data = load_data(args.seed)
    target = one_hot(data.y_train)
    rng = np.random.default_rng(args.seed)
    initial_state = model.state_dict()
    best_state = model.state_dict()
    history = []
    best_loss, best_epoch = float("inf"), 0
    max_pending = 0.0
    max_eligibility_bytes = 0
    start = perf_counter()
    for epoch in range(args.epochs + 1):
        total_energy = 0.0
        rep_spikes = error_spikes = 0
        if epoch:
            order = rng.permutation(len(data.x_train))
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                result = model.simulate(data.x_train[indices], target[indices], args.steps, args.burn_in)
                if not all(np.isfinite(g).all() for g in result["dw"] + result["db"]):
                    raise FloatingPointError("non-finite local updates")
                model.step(result["dw"], result["db"], args.lr)
                total_energy += result["mean_error_energy"] * len(indices)
                rep_spikes += result["representation_spikes"]
                error_spikes += result["error_spikes"]
                max_pending = max(max_pending, result["max_pending_thresholds"])
                max_eligibility_bytes = max(max_eligibility_bytes, result.get("eligibility_bytes", 0))
        val = evaluate(model, data.x_val, data.y_val, args.eval_steps)
        history.append({"epoch": epoch, "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                        "mean_training_error_energy": total_energy / len(target) if epoch else "",
                        "representation_spikes": rep_spikes, "error_spikes": error_spikes,
                        "elapsed_seconds": perf_counter() - start})
        if not np.isfinite(val["loss"]):
            raise FloatingPointError("non-finite validation loss")
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch
            best_state = model.state_dict()
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d} | native IF val loss {val['loss']:.4f} | "
                  f"accuracy {val['accuracy']:.2%}", flush=True)
    training_seconds = perf_counter() - start
    model.load_state_dict(best_state)
    validation = evaluate(model, data.x_val, data.y_val, args.eval_steps)
    test = None
    delta_accuracy = None
    if not args.validation_only:
        test = evaluate(model, data.x_test, data.y_test, args.eval_steps)
        # Separately evaluate the SAME weights under the delta deployment model.
        delta = FeedforwardSNN(model.weights, model.biases, args.dt, args.threshold)
        delta_result = delta.run(data.x_test, args.eval_steps)
        delta_accuracy = float(np.mean(delta_result.predictions == data.y_test))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "initial_weights.npz", **initial_state)
    np.savez(args.output / "weights.npz", **best_state)
    np.savez(args.output / "split_indices.npz", train=data.train_indices,
             val=data.val_indices, test=data.test_indices)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    metrics = {"config": {**vars(args), "output": str(args.output)},
               "architecture": sizes, "activation": "if_only" if args.stdp else "relu", "dtype": "float64",
               "method": "experimental_error_modulated_pair_stdp" if args.stdp else "experimental_native_if_trace_pc", "random_initialization": True,
               "best_epoch": best_epoch, "best_val_loss": best_loss,
               "native_if_validation": validation,
               "native_if_test": test, "delta_if_test_accuracy": delta_accuracy,
               "max_training_pending_thresholds": max_pending,
               "max_eligibility_bytes": max_eligibility_bytes,
               "training_seconds": training_seconds}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.validation_only:
        print(f"Best epoch {best_epoch}; native IF val {validation['accuracy']:.2%}; "
              f"test not evaluated; training {training_seconds:.2f}s")
    else:
        print(f"Best epoch {best_epoch}; native IF test {test['accuracy']:.2%}; "
              f"delta IF test {delta_accuracy:.2%}; training {training_seconds:.2f}s")



if __name__ == "__main__":
    main()
