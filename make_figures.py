"""Draw the figures for docs/tutorial.zh.md and docs/tutorial.en.md.

    uv run --offline python make_figures.py

Every figure is computed from the real code and data (seed 42), so rerun this
after changing causal_pc.py or pc.py. Training takes about two minutes.
Figure text is in English so both tutorials can share the same images.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import causal_pc as cpc
from causal_pc import ALPHA, IF, STEPS, CausalPC, Eligibility, surrogate_slope
from data import load_data, one_hot
from mlp import MLP
from pc import PC

OUT = Path(__file__).parent / "docs" / "figures"
BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#6b46c1", "#718096"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def spike_times(spikes):
    return np.nonzero(spikes)[0]


# --- 1. Integrate-and-fire neuron ---------------------------------------------------------

def fig_if_neuron():
    charge = 0.3125  # 5/16: exact in binary, so no 0.999... surprises
    neuron = IF((1,))
    before, after, fired = [], [], []
    for _ in range(16):
        u, s = neuron.step(np.array([charge]))
        before.append(u[0]); after.append(neuron.voltage[0]); fired.append(s[0])
    t = np.arange(16)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [1.6, 1]})
    for k in t:
        ax.plot([k, k], [after[k - 1] if k else 0, before[k]], color=BLUE, lw=1.5)
        if fired[k]:
            ax.plot([k, k + 0.0], [before[k], after[k]], color=RED, lw=1.5)
        ax.plot([k, k + 1], [after[k], after[k]], color=BLUE, lw=1.5)
    ax.scatter(t[np.array(fired) > 0], np.array(before)[np.array(fired) > 0], color=RED, zorder=3,
               label="spike: voltage reached 1, subtract 1")
    ax.axhline(cpc.THRESHOLD, color=GRAY, ls="--", lw=1)
    ax.text(15.5, 1.02, "threshold = 1", ha="right", va="bottom", color=GRAY)
    ax.set(title=f"One IF neuron, charge {charge} every step", xlabel="time step", ylabel="membrane voltage",
           ylim=(0, 1.35))
    ax.legend(loc="upper left", frameon=False)

    charges = np.linspace(0, 1, 41)
    counts = []
    for q in charges:
        n = IF((1,))
        counts.append(sum(n.step(np.array([q]))[1][0] for _ in range(STEPS)))
    ax2.plot(charges, counts, color=BLUE)
    ax2.plot(charges, STEPS * charges, color=GRAY, ls=":", label="32 x charge")
    ax2.set(title="Spikes in 32 steps", xlabel="charge per step", ylabel="spike count")
    ax2.legend(frameon=False)
    save(fig, "if_neuron.png")


# --- 2. Pixels to spikes ------------------------------------------------------------------

def fig_input_encoding(data):
    x = data.x_train[:1]
    encoder = IF(x.shape)
    raster = np.array([encoder.step(cpc.INPUT_GAIN * x)[1][0] for _ in range(STEPS)])  # (32, 64)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), gridspec_kw={"width_ratios": [1, 2.6, 1]})
    axes[0].imshow(x.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
    axes[0].set(title=f"Digit {data.y_train[0]} (8x8 pixels)", xticks=[], yticks=[])
    for i in range(64):
        times = spike_times(raster[:, i])
        axes[1].scatter(times, np.full(len(times), i), s=3, color="black", marker="|")
    axes[1].set(title="Input spikes: each pixel adds 0.5 x brightness per step", xlabel="time step",
                ylabel="pixel index (row by row)", xlim=(-0.5, STEPS - 0.5), ylim=(64, -1))
    axes[2].imshow(raster.sum(axis=0).reshape(8, 8), cmap="gray_r", vmin=0, vmax=STEPS)
    axes[2].set(title="Spike count per pixel", xticks=[], yticks=[])
    save(fig, "input_encoding.png")


# --- 3. Surrogate slope -------------------------------------------------------------------

def fig_surrogate():
    u = np.linspace(-0.5, 2.5, 601)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3))
    ax.plot(u, (u >= 1).astype(float), color=BLUE)
    ax.set(title="Spike as a function of voltage", xlabel="pre-reset voltage u", ylabel="spike",
           yticks=[0, 1])
    ax.text(1.05, 0.5, "jumps at u = 1:\nslope is 0 everywhere\nelse, infinite at 1", color=GRAY)
    ax2.plot(u, surrogate_slope(u), color=ORANGE)
    ax2.axvline(1, color=GRAY, ls="--", lw=1)
    ax2.set(title="Surrogate g(u) = 0.5 / (1 + |u-1| / 0.5)^2", xlabel="pre-reset voltage u",
            ylabel="slope used for learning")
    save(fig, "surrogate.png")


# --- 4. Low-pass trace --------------------------------------------------------------------

def low_pass(events):
    trace, value = [], 0.0
    for e in events:
        value += ALPHA * (e - value)
        trace.append(value)
    return np.array(trace)


def fig_trace():
    t = np.arange(STEPS)
    teacher = (t % cpc.TEACHER_EVERY == cpc.TEACHER_EVERY - 1).astype(float)
    output = np.zeros(STEPS)
    output[[2, 6, 7, 12, 13, 21, 25]] = 1
    fig, axes = plt.subplots(3, 1, figsize=(9, 4.6), sharex=True)
    for ax, events, color, name in [(axes[0], teacher, GREEN, "teacher (correct class)"),
                                    (axes[1], output, BLUE, "output neuron")]:
        ax.vlines(spike_times(events), 0, 1, color=color, lw=2, label=f"{name} spikes")
        ax.plot(t, low_pass(events), color=color, alpha=0.6, label="its low-pass trace")
        ax.set(ylim=(0, 1.1), yticks=[0, 1])
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    error = low_pass(teacher - output)
    axes[2].axhline(0, color=GRAY, lw=0.8)
    axes[2].fill_between(t, error, where=error > 0, color=GREEN, alpha=0.4, step=None, label="too few spikes")
    axes[2].fill_between(t, error, where=error < 0, color=RED, alpha=0.4, label="too many spikes")
    axes[2].plot(t, error, color="black", lw=1)
    axes[2].set(ylabel="error", xlabel="time step")
    axes[2].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    axes[0].set_title("Output error = low-pass(teacher - output), alpha = 1 - exp(-1/2)")
    save(fig, "trace.png")


# --- 5. Continuous PC vs backprop ---------------------------------------------------------

def cosine(a, b):
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def fig_pc(data):
    x, target = data.x_train[:64], one_hot(data.y_train[:64])
    mlp = MLP((64, 32, 10), seed=42)
    _, bp_dw, _ = mlp.loss_and_gradients(x, target)
    _, energies = PC((64, 32, 10), seed=42, inference_steps=100, dt=0.1).infer(x, target)

    steps = [1, 2, 3, 5, 8, 12, 20, 30, 50, 100]
    sims = []
    for n in steps:
        _, pc_dw, _ = PC((64, 32, 10), seed=42, inference_steps=n, dt=0.1).loss_and_gradients(x, target)
        sims.append([cosine(p, b) for p, b in zip(pc_dw, bp_dw)])
    sims = np.array(sims)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3))
    ax.plot(energies, color=PURPLE)
    ax.axvline(30, color=GRAY, ls="--", lw=1)
    ax.text(31, energies[0] * 0.95, "reference uses 30 steps", color=GRAY)
    ax.set(title="PC energy while hidden states relax", xlabel="inference step", ylabel="energy")
    ax2.plot(steps, sims[:, 0], "o-", color=BLUE, label="input -> hidden")
    ax2.plot(steps, sims[:, 1], "o-", color=ORANGE, label="hidden -> output")
    ax2.set(xscale="log", ylim=(0, 1.02), title="PC update vs. backprop gradient",
            xlabel="inference steps (log)", ylabel="cosine similarity")
    ax2.legend(frameon=False, loc="lower right")
    save(fig, "pc_vs_bp.png")
    return sims


# --- 6. Architecture diagram --------------------------------------------------------------

def fig_architecture():
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set(xlim=(0, 10.2), ylim=(0, 5.2)); ax.axis("off")

    def box(x, y, text, color, w=1.9, h=0.75):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04",
                                    facecolor=color, edgecolor="none", alpha=0.18))
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04",
                                    facecolor="none", edgecolor=color, lw=1.4))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5)

    def arrow(a, b, color="black", text="", style="-|>", ls="-", rad=0.0, offset=(0, 0.12)):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.3,
                                     ls=ls, connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center",
                    fontsize=7.5, color=color)

    box(1.1, 2.6, "input IF\n64 pixels", GRAY)
    box(4.0, 3.9, "hidden prediction\n32 IF", BLUE)
    box(4.0, 1.3, "hidden representation\n32 IF", GREEN)
    box(7.3, 1.3, "output IF\n10 classes", ORANGE)
    box(7.3, 3.9, "teacher spikes\nt = 3, 7, ..., 31", GRAY)
    box(5.7, 2.6, "hidden error\nlow-pass(repr - pred)", RED, w=2.3, h=0.7)
    box(8.9, 2.6, "output error\nlow-pass(teacher - out)", RED, w=2.3, h=0.7)

    arrow((2.05, 2.8), (3.05, 3.75), BLUE, "W0, b0", offset=(-0.3, 0.05))
    arrow((2.05, 2.4), (3.05, 1.45), GREEN, "same charge", offset=(-0.35, -0.25))
    arrow((4.95, 1.3), (6.35, 1.3), ORANGE, "W1, b1")
    arrow((4.4, 3.5), (5.3, 2.95), RED)
    arrow((4.4, 1.7), (5.3, 2.25), RED)
    arrow((7.3, 3.5), (8.6, 2.95), RED)
    arrow((7.7, 1.7), (8.6, 2.25), RED)
    arrow((8.7, 2.22), (4.6, 0.85), PURPLE, "feedback to the next step:\nclip(8 x (error x slope) W1^T - 0.25 x hidden error)",
          ls="--", rad=-0.35, offset=(0.6, -1.25))
    ax.text(5.0, 5.0, "One training time step. Red boxes are errors; each layer learns only from its own.",
            ha="center", fontsize=8.5, color=GRAY)
    save(fig, "architecture.png")


# --- 7. Record one batch in detail --------------------------------------------------------

def record_batch(model, x, target, synapse):
    """Mirror CausalPC.loss_and_gradients, keeping per-step history for sample 0.

    `synapse` = (layer, i, j). Checked against the real method at the end so the
    figures cannot drift away from the reference.
    """
    layer, i, j = synapse
    (w0, w1), (b0, b1) = model.weights, model.biases
    n, hidden = len(x), w0.shape[1]
    encoder, prediction, representation, output = IF(x.shape), IF((n, hidden)), IF((n, hidden)), IF(target.shape)
    hidden_error, output_error, feedback = np.zeros((n, hidden)), np.zeros(target.shape), np.zeros((n, hidden))
    eligibility = [Eligibility(n, *w0.shape), Eligibility(n, *w1.shape)]
    back = model.feedback_weights()
    keys = ["inputs", "predicted", "hidden", "output", "teacher", "hidden_error", "output_error", "feedback",
            "pre", "u", "slope", "p", "lam", "err"]
    rec = {k: [] for k in keys}
    for t in range(STEPS):
        _, inputs = encoder.step(cpc.INPUT_GAIN * x)
        hidden_charge = inputs @ w0 + b0
        u_prediction, predicted = prediction.step(hidden_charge)
        _, hidden_spikes = representation.step(hidden_charge + feedback)
        u_output, output_spikes = output.step(hidden_spikes @ w1 + b1)
        teacher = target if t % cpc.TEACHER_EVERY == cpc.TEACHER_EVERY - 1 else np.zeros_like(target)
        hidden_error += ALPHA * (hidden_spikes - predicted - hidden_error)
        output_error += ALPHA * (teacher - output_spikes - output_error)
        output_slope = surrogate_slope(u_output)
        eligibility[0].update(inputs, surrogate_slope(u_prediction), hidden_error)
        eligibility[1].update(hidden_spikes, output_slope, output_error)
        feedback = np.clip(model.feedback_gain * ((output_error * output_slope) @ back)
                           - cpc.FEEDBACK_LEAK * hidden_error, -cpc.FEEDBACK_CLIP, cpc.FEEDBACK_CLIP)

        pre, u, err = [(inputs, u_prediction, hidden_error), (hidden_spikes, u_output, output_error)][layer]
        for k, v in [("inputs", inputs), ("predicted", predicted), ("hidden", hidden_spikes),
                     ("output", output_spikes), ("teacher", teacher), ("hidden_error", hidden_error),
                     ("output_error", output_error), ("feedback", feedback)]:
            rec[k].append(v[0].copy())
        rec["pre"].append(pre[0, i]); rec["u"].append(u[0, j]); rec["slope"].append(surrogate_slope(u[0, j]))
        rec["p"].append(eligibility[layer].voltage[0, i, j]); rec["lam"].append(eligibility[layer].trace[0, i, j])
        rec["err"].append(err[0, j])

    _, dw, _ = model.loss_and_gradients(x, target)
    mine = [e.gradient[:-1] / (n * STEPS) for e in eligibility]
    assert all(np.allclose(a, b) for a, b in zip(dw, mine)), "make_figures drifted from causal_pc.py"
    return {k: np.array(v) for k, v in rec.items()}


def raster(ax, spikes, color, title, ylabel):
    for unit in range(spikes.shape[1]):
        times = spike_times(spikes[:, unit])
        ax.scatter(times, np.full(len(times), unit), s=6, color=color, marker="|")
    ax.set(title=title, ylabel=ylabel, xlim=(-0.5, STEPS - 0.5), ylim=(spikes.shape[1] - 0.5, -0.5))


def fig_rasters(rec, label, name, when):
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharex=True)
    raster(axes[0, 0], rec["predicted"], BLUE, "Hidden prediction (input only)", "hidden unit")
    raster(axes[0, 1], rec["hidden"], GREEN, "Hidden representation (input + feedback)", "hidden unit")
    differ = rec["predicted"] != rec["hidden"]
    t, unit = np.nonzero(differ)
    axes[0, 1].scatter(t, unit, s=22, facecolors="none", edgecolors=RED, lw=0.7, label="differs from prediction")
    axes[0, 1].legend(frameon=False, loc="lower right", fontsize=7)
    raster(axes[1, 0], rec["output"], ORANGE, f"Output spikes (correct class = {label})", "class")
    ts = spike_times(rec["teacher"][:, label])
    axes[1, 0].scatter(ts, np.full(len(ts), label), s=40, color=GREEN, marker="v", label="teacher")
    axes[1, 0].set_yticks(range(10))
    axes[1, 0].legend(frameon=False, loc="lower right", fontsize=7)
    axes[1, 1].plot(rec["output_error"][:, label], color=GREEN, label=f"output error, class {label}")
    other = np.abs(rec["output_error"]).sum(axis=0)
    other[label] = -1
    k = int(other.argmax())
    axes[1, 1].plot(rec["output_error"][:, k], color=RED, label=f"output error, class {k}")
    axes[1, 1].plot(np.abs(rec["hidden_error"]).mean(axis=1), color=BLUE, label="mean |hidden error|")
    axes[1, 1].axhline(0, color=GRAY, lw=0.8)
    axes[1, 1].set(title="Errors over time", ylabel="error")
    axes[1, 1].legend(frameon=False, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("time step")
    fig.suptitle(f"One training sample, {when}", fontweight="bold")
    save(fig, name)


def fig_eligibility(rec, synapse):
    _, i, j = synapse
    t = np.arange(STEPS)
    fig, axes = plt.subplots(4, 1, figsize=(9, 6.4), sharex=True)
    axes[0].vlines(spike_times(rec["pre"]), 0, 1, color=GREEN, lw=2)
    axes[0].set(title=f"Synapse hidden unit {i} -> output class {j}", ylabel="pre spike", yticks=[])
    axes[1].plot(t, rec["u"], color=ORANGE, marker=".", label="output neuron's pre-reset voltage u")
    axes[1].set_ylabel("u")
    axes[1].axhline(1, color=GRAY, ls="--", lw=0.8)
    ax_s = axes[1].twinx()
    ax_s.plot(t, rec["slope"], color=GRAY, lw=1, label="surrogate slope g(u)")
    ax_s.spines["right"].set_visible(True); ax_s.set_ylabel("g(u)", color=GRAY)
    axes[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7)
    ax_s.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=7)
    axes[2].plot(t, rec["p"], color=BLUE, marker=".", label="p: d(voltage)/d(weight), after reset")
    axes[2].plot(t, rec["lam"], color=PURPLE, marker=".", label="lambda: eligibility trace")
    axes[2].legend(frameon=False, fontsize=7)
    contribution = -rec["err"] * rec["lam"]
    axes[3].bar(t, contribution, color=np.where(contribution > 0, RED, GREEN))
    axes[3].axhline(0, color=GRAY, lw=0.8)
    axes[3].set(ylabel="-error x lambda", xlabel="time step",
                title="Per-step gradient contribution (green: raise the weight, red: lower it)")
    save(fig, "eligibility.png")


# --- 8. Training ---------------------------------------------------------------------------

def train(data, mode, epochs, seed=42):
    model = CausalPC((64, 32, 10), seed, feedback_mode=mode)
    initial = model.state_dict()
    target = one_hot(data.y_train)
    rng = np.random.default_rng(seed)
    curve = [np.mean(model.predict(data.x_val) == data.y_val)]
    for _ in range(epochs):
        order = rng.permutation(len(target))
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            _, dw, db = model.loss_and_gradients(data.x_train[batch], target[batch])
            model.step(dw, db, 1.0)
        curve.append(np.mean(model.predict(data.x_val) == data.y_val))
    print(f"trained {mode} for {epochs} epochs: val {curve[-1]:.2%}")
    return model, initial, np.array(curve)


def fig_learning(curves):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (mode, curve), color in zip(curves.items(), [BLUE, GREEN, RED]):
        ax.plot(100 * curve, color=color, label=f"{mode} (final {100 * curve[-1]:.1f}%)")
    ax.axhline(90, color=GRAY, ls="--", lw=1)
    ax.text(1, 90.5, "contest threshold 90%", color=GRAY)
    ax.set(title="Validation accuracy while training (seed 42)", xlabel="epoch", ylabel="accuracy (%)",
           ylim=(0, 100))
    ax.legend(frameon=False, loc="lower right", title="feedback weights")
    save(fig, "learning_curves.png")


def fig_receptive_fields(initial, model):
    order = np.argsort(-np.linalg.norm(model.weights[0] - initial["weight_0"], axis=0))[:16]
    change = model.weights[0] - initial["weight_0"]
    fig, axes = plt.subplots(3, 16, figsize=(11, 2.7))
    for row, (w, name) in enumerate([(initial["weight_0"], "before"), (model.weights[0], "after"),
                                     (change, "change")]):
        limit = np.abs(w[:, order]).max()
        for col, unit in enumerate(order):
            axes[row, col].imshow(w[:, unit].reshape(8, 8), cmap="RdBu_r", vmin=-limit, vmax=limit)
            axes[row, col].set(xticks=[], yticks=[])
        axes[row, 0].set_ylabel(name, rotation=0, ha="right", va="center")
    fig.suptitle("Input weights (8x8) of the 16 hidden units that changed most; red +, blue -", fontweight="bold")
    save(fig, "receptive_fields.png")


def fig_confusion(model, data):
    counts = model.spike_counts(data.x_val)
    predicted = counts.argmax(axis=1)
    matrix = np.zeros((10, 10), int)
    np.add.at(matrix, (data.y_val, predicted), 1)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
    ax.imshow(matrix, cmap="Blues")
    for r in range(10):
        for c in range(10):
            if matrix[r, c]:
                ax.text(c, r, matrix[r, c], ha="center", va="center", fontsize=7,
                        color="white" if matrix[r, c] > matrix.max() / 2 else "black")
    ax.set(title=f"Validation: {np.trace(matrix)}/{len(predicted)} correct", xlabel="predicted",
           ylabel="true", xticks=range(10), yticks=range(10))
    pick = [int(np.nonzero(data.y_val == d)[0][0]) for d in range(10)]
    ax2.imshow(counts[pick], cmap="Oranges", aspect="auto")
    ax2.set(title="Output spike counts, one sample per digit", xlabel="output class", ylabel="true digit",
            xticks=range(10), yticks=range(10))
    save(fig, "confusion.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    fig_if_neuron()
    fig_input_encoding(data)
    fig_surrogate()
    fig_trace()
    sims = fig_pc(data)
    print("PC vs BP cosine at 30 steps:", sims[7].round(3))
    fig_architecture()

    x, target = data.x_train[:8], one_hot(data.y_train[:8])
    label = int(data.y_train[0])
    untrained = CausalPC((64, 32, 10), 42)
    rec = record_batch(untrained, x, target, synapse=(1, 0, label))
    busiest = int(rec["hidden"].sum(axis=0).argmax())
    synapse = (1, busiest, label)
    rec = record_batch(untrained, x, target, synapse)
    fig_rasters(rec, label, "rasters_untrained.png", "before training")
    fig_eligibility(rec, synapse)

    tied, initial, curve = train(data, "tied", 60)
    curves = {"tied": curve}
    for mode in ("frozen", "random"):
        curves[mode] = train(data, mode, 60)[2]
    fig_learning(curves)
    fig_rasters(record_batch(tied, x, target, synapse), label, "rasters_trained.png", "after 60 epochs")
    fig_receptive_fields(initial, tied)
    fig_confusion(tied, data)


if __name__ == "__main__":
    main()
