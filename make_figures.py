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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath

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


# --- 6. Architecture diagram ------------------------------------------------------------
# One column per layer (prediction, state, error), so a deeper net just adds columns.
# White background for papers and slides; text in Computer Modern to match the maths.

INK = {"pred": "#2b6cb0", "state": "#2f855a", "error": "#c53030", "learn": "#b7791f",
       "feedback": "#6b46c1", "gray": "#4a5568", "ink": "#1a202c", "panel": "#f4f6f8",
       "edge": "#cbd5e0"}
LIGHT = {"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
         "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
         "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}


def neuron(ax, x, y, color, size=0.45):
    """A population of IF neurons, drawn as a rounded pyramidal-cell triangle."""
    pts = [(x - size * 0.82, y - size * 0.62), (x + size * 0.82, y - size * 0.62), (x, y + size * 0.95)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=color, lw=5, joinstyle="round", zorder=4))


def error_unit(ax, x, y, r=0.34):
    ax.add_patch(Circle((x, y), r, color=INK["error"], zorder=4))


GAP = 0.13  # every connection stops this far (in data units) short of what it joins


def trimmed_arc(a, b, rad, gap=GAP):
    """The arc3 curve from a to b with `gap` cut off both ends.

    Returns the quadratic Bezier (start, control, end) of what is left and the unit
    direction at its end, for drawing synapse markers.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = (a + b) / 2 + rad * np.array([b[1] - a[1], -(b[0] - a[0])])
    point = lambda s: (1 - s) ** 2 * a + 2 * (1 - s) * s * c + s ** 2 * b
    slope = lambda s: 2 * (1 - s) * (c - a) + 2 * s * (b - c)
    length = np.sum(np.linalg.norm(np.diff([point(s) for s in np.linspace(0, 1, 41)], axis=0), axis=1))
    s0, s1 = gap / length, 1 - gap / length
    start, end = point(s0), point(s1)
    control = start + (s1 - s0) / 2 * slope(s0)
    direction = slope(s1) / np.linalg.norm(slope(s1))
    return (start, control, end), direction


def arc_patch(ax, a, b, color, rad, style, lw, ls, alpha, gap=GAP):
    (start, control, end), direction = trimmed_arc(a, b, rad, gap)
    path = MplPath([start, control, end], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle=style, mutation_scale=13, color=color, lw=lw, ls=ls,
                                 alpha=alpha, zorder=3))
    return end, direction


def curve(ax, a, b, color, rad=0.0, lw=2.0, ls="-", alpha=1.0):
    arc_patch(ax, a, b, color, rad, "-|>", lw, ls, alpha)


def on_arc(start, end, rad, s):
    """Point at fraction s along matplotlib's arc3 connection (a quadratic Bezier)."""
    (x0, y0), (x2, y2) = start, end
    cx = (x0 + x2) / 2 + rad * (y2 - y0)
    cy = (y0 + y2) / 2 - rad * (x2 - x0)
    return ((1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s ** 2 * x2,
            (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s ** 2 * y2)


def text(ax, x, y, s, color=INK["ink"], size=19, **kw):
    ax.text(x, y, s, color=color, fontsize=size, zorder=6, **kw)


def role(ax, x, y, s):
    text(ax, x, y, s, color=INK["gray"], size=12.5, ha="center", va="top")


def panel(ax, x0, x1, title):
    ax.add_patch(FancyBboxPatch((x0, 1.25), x1 - x0, 7.05, boxstyle="round,pad=0.05,rounding_size=0.35",
                                facecolor=INK["panel"], edgecolor=INK["edge"], lw=1.0, zorder=1))
    text(ax, (x0 + x1) / 2, 8.55, title, color=INK["gray"], size=15, ha="center")


def synapse(ax, a, b, color, kind, rad=0.0, lw=1.5, ls="-", alpha=1.0):
    """A connection ending in a dot (excitatory, +), a flat bar (inhibitory, -) or an
    arrowhead (a weight matrix whose entries can have either sign)."""
    end, (dx, dy) = arc_patch(ax, a, b, color, rad, "-|>" if kind == "signed" else "-", lw, ls, alpha)
    if kind == "exc":
        ax.add_patch(Circle(end, 0.085, color=color, alpha=alpha, zorder=5))
    elif kind == "inh":
        # The bar sits across the arc's final direction.
        px, py = -dy * 0.16, dx * 0.16
        ax.plot([end[0] - px, end[0] + px], [end[1] - py, end[1] + py], color=color, lw=lw * 1.6,
                alpha=alpha, solid_capstyle="butt", zorder=5)


def layer(ax, x, pred, state, error, state_role, self_feedback=False):
    """One column: prediction (top), state (bottom), their error (left, between them)."""
    neuron(ax, x, 6.7, INK["pred"]); text(ax, x, 7.35, pred, ha="center")
    text(ax, x + 0.6, 6.55, "prediction", color=INK["gray"], size=12.5, va="center")
    neuron(ax, x, 2.6, INK["state"]); text(ax, x, 1.75, state, ha="center"); role(ax, x, 1.55, state_role)
    ex = x - 1.7
    error_unit(ax, ex, 4.65); text(ax, ex - 0.45, 4.5, error, ha="right"); role(ax, ex - 0.62, 4.1, "error")
    # error = state - prediction: the state excites it, the prediction inhibits it
    synapse(ax, (x - 0.4, 6.3), (ex + 0.22, 4.93), INK["ink"], "inh", rad=0.15, alpha=0.8)
    synapse(ax, (x - 0.45, 3.0), (ex + 0.24, 4.38), INK["ink"], "exc", rad=-0.25, alpha=0.8)
    if self_feedback:
        # ... and the error pulls the state back towards the prediction (the -0.25 term in f)
        synapse(ax, (ex + 0.3, 4.47), (x - 0.22, 3.08), INK["feedback"], "inh", rad=-0.25, ls=(0, (5, 3)))
        text(ax, x - 0.55, 4.0, "0.25", color=INK["feedback"], size=14)


def legend_row(ax, y):
    """Key for the synapse ends, centred under the figure."""
    for x, kind, label in [(3.7, "exc", r"excitatory ($+$)"), (7.6, "inh", r"inhibitory ($-$)"),
                           (11.4, "signed", "weight matrix (either sign)")]:
        synapse(ax, (x - 0.9, y), (x - 0.1, y), INK["ink"], kind)
        text(ax, x + 0.1, y, label, color=INK["gray"], size=13, va="center")


def fig_architecture():
    c = INK
    with plt.rc_context(LIGHT):
        fig, ax = plt.subplots(figsize=(12, 7.8))
        ax.set(xlim=(0, 16), ylim=(-2.2, 9.2), aspect="equal")
        ax.axis("off")

        # One column per layer; hidden and output have the same three parts.
        panel(ax, 0.5, 3.4, "layer 0: input")
        panel(ax, 5.3, 9.9, "layer 1: hidden")
        panel(ax, 11.3, 15.9, "layer 2: output")
        neuron(ax, 1.95, 2.6, c["state"]); text(ax, 1.95, 1.75, r"$a_t$", ha="center")
        role(ax, 1.95, 1.55, "state = image\n(clamped)")
        layer(ax, 8.4, r"$\hat h_t$", r"$h_t$", r"$e^h_t$", "state, its charge is\n" + r"$a_t W_0 + b_0 + f_t$",
              self_feedback=True)
        layer(ax, 14.4, r"$\hat y_t$", r"$y_t$", r"$e^y_t$", "state = teacher\n(clamped)")

        # Forward charge from the state below. Both hidden populations read the input through
        # the same W0; the hidden state also gets feedback. The output state is the teacher.
        w0_top, w0_low, w1 = ((2.45, 2.85), (7.85, 6.55), -0.12), ((2.5, 2.45), (7.8, 2.45), 0.0), \
            ((8.9, 2.9), (13.85, 6.55), -0.1)
        for start, end, rad in (w0_top, w0_low, w1):
            synapse(ax, start, end, c["ink"], "signed", rad=rad, lw=2.0)
        text(ax, 3.9, 5.0, r"$W_0$", color=c["gray"], size=17)
        text(ax, 4.2, 1.9, r"$W_0$ (shared)", color=c["gray"], size=17, ha="center")
        text(ax, 10.55, 5.25, r"$W_1$", color=c["gray"], size=17)

        # Feedback from the output error, applied on the next step.
        synapse(ax, (12.4, 4.32), (8.95, 2.6), c["feedback"], "signed", rad=0.12, lw=2.0, ls=(0, (5, 3)))
        text(ax, 10.75, 2.35, r"$W_1^{\top}$", color=c["feedback"], size=17, ha="center")
        text(ax, 8.2, -0.15, r"$f_{t+1}=\mathrm{clip}\,(\,8\,(e^y_t\odot g^y_t)\,W_1^{\top}-0.25\,e^h_t\,)$",
             color=c["feedback"], size=16, ha="center")
        text(ax, 8.2, -0.6, "feedback charge (both purple paths): computed now, added to the hidden state's "
             "charge at step t+1", color=c["feedback"], size=12.5, ha="center")

        # Where learning happens: each error unit updates the weights that predict its layer.
        # W0 is one matrix used by both hidden populations, so its update changes both paths.
        for error_at, targets, name in [((6.7, 4.65), [(w0_top, 0.78), (w0_low, 0.62)], r"$\Delta W_0$"),
                                        ((12.7, 4.65), [(w1, 0.78)], r"$\Delta W_1$")]:
            for (start, end, rad), s in targets:
                x, y = on_arc(start, end, rad, s)
                below = y < error_at[1]
                tail = (error_at[0] - 0.28, error_at[1] - 0.22) if below else (error_at[0] - 0.12, error_at[1] + 0.36)
                curve(ax, tail, (x, y), c["learn"], lw=1.8, ls=(0, (3, 2)))
                if not below:
                    text(ax, x - 0.15, y + 0.12, name, color=c["learn"], size=17, ha="right")

        legend_row(ax, -1.15)
        ax.text(8.2, -1.6, "Each layer is one column: a prediction, a state and their error.\n"
                "A deeper network inserts more columns like layer 1.",
                color=c["ink"], fontsize=16, ha="center", va="top", linespacing=1.3)
        fig.savefig(OUT / "architecture.png", dpi=150, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        print("wrote architecture.png")


GHOST = dict(fill=False, ec="#a0aec0", lw=1.3, ls=(0, (3, 2)), zorder=4)


def ghost_neuron(ax, x, y, size=0.45):
    pts = [(x - size * 0.82, y - size * 0.62), (x + size * 0.82, y - size * 0.62), (x, y + size * 0.95)]
    ax.add_patch(Polygon(pts, closed=True, joinstyle="round", **GHOST))


def fig_inference():
    """Same layout as the training diagram; parts that are switched off are dashed grey."""
    c, off = INK, "#a0aec0"
    with plt.rc_context(LIGHT):
        fig, ax = plt.subplots(figsize=(12, 7.2))
        ax.set(xlim=(0, 16), ylim=(-1.2, 9.2), aspect="equal")
        ax.axis("off")
        panel(ax, 0.5, 3.4, "layer 0: input")
        panel(ax, 5.3, 9.9, "layer 1: hidden")
        panel(ax, 11.3, 15.9, "layer 2: output")

        neuron(ax, 1.95, 2.6, c["state"]); text(ax, 1.95, 1.75, r"$a_t$", ha="center")
        role(ax, 1.95, 1.55, "state = image\n(clamped)")
        for x, pred, state, error, note in [(8.4, r"$\hat h_t$", r"$h_t$", r"$e^h_t$", "no feedback,\nso it equals " + r"$\hat h_t$"),
                                            (14.4, r"$\hat y_t$", r"$y_t$", r"$e^y_t$", "no teacher")]:
            neuron(ax, x, 6.7, c["pred"]); text(ax, x, 7.35, pred, ha="center")
            ghost_neuron(ax, x, 2.6); text(ax, x, 1.75, state, color=off, ha="center")
            text(ax, x, 1.55, note, color=off, size=12.5, ha="center", va="top")
            ax.add_patch(Circle((x - 1.7, 4.65), 0.34, **GHOST))
            text(ax, x - 2.15, 4.5, error, color=off, ha="right")
            role(ax, x - 2.32, 4.1, "no error")

        # The only signals left: one feed-forward IF chain.
        curve(ax, (2.45, 2.85), (7.85, 6.55), c["ink"], rad=-0.12)
        text(ax, 3.9, 5.0, r"$W_0$", color=c["gray"], size=17)
        curve(ax, (8.9, 6.6), (13.85, 6.6), c["ink"])
        text(ax, 11.4, 6.85, r"$W_1$", color=c["gray"], size=17, ha="center")
        text(ax, 14.4, 5.95, "count each output's spikes\n" + r"over $t=0,\dots,31$;" + "\n"
             + r"class $=\arg\max$ count", color=c["ink"], size=13, ha="center", va="top")

        ax.text(8.2, -0.15, "Inference: no teacher, no feedback, no learning.\n"
                "The hidden state equals the prediction, so one feed-forward IF chain is all that runs.",
                color=c["ink"], fontsize=16, ha="center", va="top", linespacing=1.3)
        fig.savefig(OUT / "inference.png", dpi=150, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        print("wrote inference.png")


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
    fig_inference()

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
