# From backprop to a causal PC-SNN, step by step

[中文版](tutorial.zh.md) · [Full derivations](causal_pc_math.md) · [Contest rules](contest.md)

This tutorial starts from the neural network you have probably seen before and adds one idea at a time: prediction errors, spikes, and time. It ends at the causal PC-SNN used in the contest. You do not need to know backpropagation already; section 1 starts from what a gradient is. Every figure is computed from the real code and data by [`make_figures.py`](../make_figures.py), so rerunning it updates the figures whenever the code changes.

All sections use the same data: sklearn's `digits`, 1,797 handwritten digits of 8×8 pixels, with brightness between 0 and 1. The task is to say which digit, 0 to 9, each image shows.

---

## 0. Why bother?

Almost every neural network today learns with **backpropagation** (BP). It works very well, but as a model of how the brain learns it has three awkward parts:

1. **It runs backwards in time.** BP first runs the whole computation forward, then sends the error back from the end to the start. Neurons have no moment where they rewind.
2. **It needs distant information.** To update one synapse you need the output error after it has been transformed through every layer in between, not just what the two neurons at that synapse know.
3. **The backward path must know the forward weights.** Sending the error back means multiplying by the transpose of the forward weights. This is the **weight transport problem**: how would the backward pathway know the forward weights exactly?

**Predictive coding** (PC) is one answer. Each layer tries to **predict** the activity it will receive, and learning uses only **local** signals: how wrong those predictions were. The goal of this tutorial is to understand how a PC network that **uses spikes and only ever runs forward in time** learns to recognise digits.

---

## 1. The starting point: an ordinary network and backprop

### How the network computes an answer

The network is `64 → 32 → 10`: 64 pixels, 32 hidden units and 10 outputs, one per digit. Every layer does the same thing:

$$
z = a_{\text{previous}} W + b,\qquad a = f(z)
$$

$W$ is the weight matrix, $b$ the bias and $f$ the activation function. The hidden layer uses ReLU, $f(z)=\max(0,z)$; the output layer has no activation. The largest output is the network's guess.

### What is a gradient?

One number measures how wrong the network is. It is called the **loss**; here it is the squared error

$$
L = \tfrac12 \sum_k (\text{output}_k - \text{target}_k)^2
$$

The target is one-hot: 1 for the correct digit and 0 everywhere else.

Training means changing the weights so that $L$ goes down. The **gradient** $\partial L / \partial w$ answers one question: "if this weight goes up a little, how much does the loss change?" If the gradient is positive, raising the weight makes things worse, so we lower it, and the other way round. Each update takes a small step against the gradient:

$$
w \leftarrow w - \eta\,\frac{\partial L}{\partial w}
$$

The learning rate $\eta$ sets the step size. This is **gradient descent**.

### Backprop: the chain rule, layer by layer

The output layer's gradient is easy because it touches the loss directly. A hidden weight is harder: it changes a hidden unit, which changes the outputs, which change the loss. The **chain rule** says these effects multiply:

$$
\frac{\partial L}{\partial w_{\text{hidden}}} =
\frac{\partial L}{\partial \text{output}}\cdot
\frac{\partial \text{output}}{\partial \text{hidden}}\cdot
\frac{\partial \text{hidden}}{\partial w_{\text{hidden}}}
$$

Backprop evaluates this product from the output end, one layer at a time. The middle factor, $\partial\,\text{output}/\partial\,\text{hidden}$, is exactly the forward weight $W_1$, so the error travels back through $W_1^\top$. That is the weight transport from point 3 above.

`mlp.py` writes all of this by hand in NumPy. After 150 epochs it reaches **96.94%** test accuracy. This is our baseline.

---

## 2. Continuous predictive coding (PC)

### A different view: let each layer predict

PC does not compute gradients directly. Instead, each layer has a **state** $s_l$ that is free to move, and each layer predicts the next:

$$
\mu_l = f(s_{l-1} W_l + b_l),\qquad e_l = s_l - \mu_l
$$

$\mu_l$ is what the layer below thinks this layer should look like, and $e_l$ is the **prediction error**. The sum of all squared errors is the **energy**:

$$
E = \tfrac12 \sum_l \|e_l\|^2
$$

### Four steps per training batch

1. **Forward initialisation**: compute the network once as usual and use that as the starting state.
2. **Clamp both ends**: fix the input layer to the image and the output layer to the correct answer.
3. **Relax the hidden states**: with the weights fixed, move the hidden states downhill in energy for a few dozen steps. A hidden unit is pulled two ways: its own prediction error pulls it back to what the layer below predicted, and the next layer's error pushes it towards whatever would make the next layer's prediction right.
4. **Update weights locally**: once the states have settled, each layer updates its weights from **its own** error and **its own** input. No signal from far away is needed.

![PC energy and its similarity to backprop](figures/pc_vs_bp.png)

**Left**: while the hidden states relax, the energy drops quickly and is nearly flat after about ten steps. The reference code uses 30.

**Right**: the direction of the PC weight update compared with the backprop gradient (cosine similarity; 1 means the same direction). After one or two relaxation steps the two are almost identical. At equilibrium the first layer is still at 0.99 and the second drops to about 0.91. So **PC is not backprop, but it points in a very similar direction** while using only local information.

`pc.py` is the reference implementation. From the same initial weights and 150 epochs it reaches **93.89%** test accuracy: a little below backprop's 96.94%, but clearly learning.

---

## 3. Spikes: the integrate-and-fire (IF) neuron

Real neurons do not pass real numbers around; they send **spikes**. The membrane voltage builds up to a threshold, the neuron fires, and the voltage resets. We use the simplest such model, the **integrate-and-fire** (IF) neuron:

$$
u_t = v_t + q_t,\qquad s_t = \mathbf 1[u_t \ge 1],\qquad v_{t+1} = u_t - s_t
$$

- $q_t$ is the charge received this step; $u_t$ is the voltage after adding it, before any reset.
- When the voltage reaches the threshold 1, the neuron fires: $s_t=1$.
- Firing **subtracts 1** instead of setting the voltage to zero. Leftover charge carries into the next step; this is a **soft reset**.
- There is no leak: without a spike, the voltage stays where it is.

![One IF neuron](figures/if_neuron.png)

**Left**: with 0.3125 of charge every step, the voltage climbs one step at a time, fires when it reaches 1 (red dots), loses 1 and keeps climbing. **Right**: the number of spikes in 32 steps is almost exactly charge × 32. So **a spike count can stand for a number**. This is called **rate coding**.

### Turning an image into spikes

The input layer has 64 IF neurons, one per pixel. Each step, each one receives $0.5\times$ its pixel's brightness. The brightest pixels fire about every other step; black pixels never fire.

![Pixels to spikes](figures/input_encoding.png)

The middle panel is a raster plot of the 64 pixels over 32 steps: each row is a pixel and each dot a spike. The right panel puts each pixel's spike count back into the 8×8 grid, and it looks almost like the original image.

---

## 4. Spikes are not differentiable: the surrogate slope

To learn, we need to know how much the result changes when a weight changes a little. But firing is a **step**: at a voltage of 0.99 nothing happens, at 1 the neuron suddenly fires.

![Step function and surrogate slope](figures/surrogate.png)

**Left**: spike as a function of voltage. Its slope is 0 everywhere except at 1, where it is infinite, so gradients are useless here.

The fix is a **surrogate slope**, the same idea the spikingjelly tutorial is built around. **The forward pass still uses the real, hard step**, but learning pretends the slope is the smooth curve on the right:

$$
g(u) = \frac{0.5}{\left(1 + |u-1|/0.5\right)^2}
$$

The closer the voltage is to threshold, the larger $g$ is. It means "this neuron almost fired (or almost did not), so a small change in its weights could well change the outcome". Far from threshold, $g$ is small: a small weight change is unlikely to change anything.

---

## 5. Adding time: low-pass traces and teacher spikes

Spikes come one at a time, so subtracting them directly gives a very jumpy signal. We pass each spike train through a **low-pass filter** to get a smoother **trace**:

$$
z_t = (1-\alpha)\,z_{t-1} + \alpha\,s_t,\qquad \alpha = 1 - e^{-1/2} \approx 0.39
$$

Each step keeps about 61% of the old value and adds the new spike.

During training, the correct class receives a **teacher spike** at steps 3, 7, 11, …, 31, and the other classes receive none. The output error is the low-passed difference between the teacher and the actual output:

![Traces and the output error](figures/trace.png)

The top two rows are the spikes and traces of the teacher and of one output neuron. The bottom row is the error: green means "too few spikes, push it up"; red means "too many spikes, push it down".

---

## 6. The causal PC-SNN

Now put PC and spikes together. One training batch is 64 images, and each runs for 32 time steps. At every step the network contains:

![Architecture](figures/architecture.png)

**Each layer is one column, and every column has the same three parts**, just like PC in section 2:

- **State** (green triangle, bottom): what the layer is actually doing.
- **Prediction** (blue triangle, top): the charge sent from the layer below (closer to the input) through the weights, i.e. how the layer below thinks this layer should fire. This is $\mu$ from section 2.
- **Error** (red circle, left): low-pass(state − prediction). The state reaches the error through an **excitatory** connection (ending in a dot) and the prediction through an **inhibitory** one (ending in a flat bar), so the two oppose each other.

The diagram uses three kinds of connection: a dot is excitatory (a $+$ in the formula), a flat bar is inhibitory (a $-$), and a plain arrowhead is a weight matrix whose entries can have either sign. The dots and bars describe **the sign of a term in the equations**, not cell types: the weight matrices contain both signs, so this model does not obey Dale's law (all outgoing synapses of a neuron sharing one sign).

Each triangle stands for a whole population of IF neurons. Layer by layer:

| | State | Prediction | Error |
|:--|:--|:--|:--|
| Layer 0: input (64) | $a_t$, clamped to the image's spikes | none | none |
| Layer 1: hidden (32) | $h_t$ (also called the hidden representation), gets **the same charge as the prediction, plus feedback** | $\hat h_t$, gets only $a_t W_0 + b_0$ | $e^h_t$ |
| Layer 2: output (10) | $y_t$, clamped to the teacher spikes | $\hat y_t$, gets $h_t W_1 + b_1$ | $e^y_t$ |

Two things to notice. First, what travels up is always the **state**: the output layer reads $h_t$, not $\hat h_t$. Second, the output layer's prediction $\hat y_t$ is the network's ordinary output; during training its state is clamped to the teacher, so its error is "teacher − output". Adding another hidden layer means **inserting one more column exactly like layer 1**: blue, green and red.

- **Learning** (gold dashed arrows, $\Delta W$): each arrow points from an error to the weights it updates. Each weight learns only from the error of the layer it predicts: $\Delta W_0 \propto e^h_t\,\lambda^0_t$ and $\Delta W_1 \propto e^y_t\,\lambda^1_t$. $\lambda$ is the eligibility from section 7. $W_0$ is **one matrix shared** by the hidden prediction and the hidden state, so $\Delta W_0$ has two arrows: one update changes both connections. (The eligibility uses the prediction neurons' voltage, because the prediction is the term of the error that the weights affect directly.)
- **Feedback** $f_{t+1}$ (purple dashed arrows) has two sources: the error of the next layer (closer to the output), sent back through $W_1^\top$, and the layer's own hidden error, which pulls the state back towards the prediction through an inhibitory connection (factor 0.25). It is computed now and added to the hidden state's charge **on the next step**:

  $$
  f_{t+1} = \operatorname{clip}_{[-0.5,\,0.5]}\!\left(8\,(e^y_t \odot g^y_t)\,W_1^\top - 0.25\,e^h_t\right),
  \qquad
  \text{charge of } h_{t+1} = a_{t+1} W_0 + b_0 + f_{t+1}
  $$

  In words: the output error times the output neurons' surrogate slope $g^y_t$ goes back through $W_1^\top$ to the hidden layer, is multiplied by 8, has 0.25 × the hidden error subtracted (pulling the hidden state back towards the prediction a little), and is clipped to ±0.5. There is no feedback on the first step, $f_0 = 0$. So the only difference between $h_t$ and $\hat h_t$ is this one term $f_t$, and the hidden error $e^h_t$ measures how far the feedback has pushed the hidden layer.

Map this back onto section 2: the hidden prediction plays the role of PC's $\mu$, and the hidden representation is the state $s$ that the next layer's error pushes around; their difference is the prediction error $e$. The difference is that continuous PC freezes time and relaxes to equilibrium, while this network **runs forward one step at a time, and feedback only affects the future**. It never goes back to change spikes that were already sent. That is what *causal* means here.

### At inference, one feed-forward chain is left

![Inference architecture](figures/inference.png)

Once training is done and the network is used to read digits, the teacher, the feedback and learning are all switched off; the figure draws those parts as dashed grey. With no feedback, $f_t = 0$, so the hidden state receives exactly the same charge as the prediction, the two hidden IF populations fire identically, and only one of them needs to run. What is left is an ordinary feed-forward spiking network: 64 input IF → 32 hidden IF → 10 output IF. After 32 steps, the output that fired most is the answer; ties go to the smaller index.

In other words, the extra parts PC adds (error units, feedback, a second hidden population) are **needed only for learning**. A trained network can run as a plain feed-forward SNN on any hardware that supports this kind of IF neuron.

![One sample before training](figures/rasters_untrained.png)

This is one sample (a 3) **before training**. Red circles in the top right mark where the representation differs from the prediction, that is, where feedback has pushed the hidden layer away from what the input alone would give. Bottom left are the output spikes: the correct class 3 fires only a little, while classes 4 and 6 fire a lot. Bottom right shows the errors: class 3's error stays positive (fire more) and class 4's negative (fire less).

---

## 7. Eligibility: how a synapse knows if it helped

The surrogate slope from section 4 only says whether, at this step, a small change in voltage would change the spike. But an IF neuron's voltage **accumulates**: charge sent through a synapse at step 5 may only make the neuron fire at step 9. So each synapse remembers how much its weight has moved the membrane voltage so far. That memory is its **eligibility**.

For each synapse $i\to j$, every step does three things (derived in [section 3 of the notes](causal_pc_math.md#eligibility)):

1. **Add the charge**: $d = p + a_i$, where $p$ is the weight's earlier effect on the voltage and $a_i$ is whether the presynaptic neuron fired this step.
2. **Turn it into an effect on firing**: $k = g(u_j)\,d$, using the surrogate slope.
3. **Reset**: $p \leftarrow d - k$. A spike subtracts the threshold, so the weight's effect on the voltage also loses the part that the spike took away.

$k$ is then low-passed exactly like the errors, giving the eligibility trace $\lambda$. The weight's gradient is the sum over steps of $-\,\text{error}\times\lambda$.

![Eligibility of one synapse](figures/eligibility.png)

This follows the synapse "hidden unit 8 → output class 3" in the sample above:

- **Row 1**: presynaptic spikes, when hidden unit 8 fires.
- **Row 2**: output neuron 3's voltage (orange) and the surrogate slope (grey). The slope is large only when the voltage is near 1.
- **Row 3**: $p$ keeps growing, because this output neuron rarely fires and so is rarely reset. The eligibility $\lambda$ rises clearly only when the slope is large.
- **Row 4**: each step's contribution to the gradient. Green means this step wants a **larger** weight: class 3 fires too little and this synapse could make it fire more. Red means a **smaller** weight: the output is already firing more than the teacher.

Summing all 32 steps and dividing by (samples × 32) gives this batch's update for this weight. Note that everything **runs forward only**: each step adds its share and moves on. Nothing needs to store the whole history and replay it backwards.

---

## 8. What it learns

Seed 42, learning rate 1.0, batches of 64, 60 epochs:

![Learning curves](figures/learning_curves.png)

The blue line (tied) is the standard version, with feedback through the current $W_1^\top$: 92.2% validation accuracy after 60 epochs. The green and red lines are the comparisons in section 9.

![The same sample after training](figures/rasters_trained.png)

After training, the same sample looks very different: almost only class 3 fires, and close to the teacher's spike times. Other classes appear once or twice at most.

![Confusion matrix and output spikes](figures/confusion.png)

**Left**: the confusion matrix on the 360 validation images; the diagonal is correct. The most common mistake is an 8 read as a 4 or a 0. **Right**: for one image of each digit, how many spikes each of the 10 output neurons fired; the darkest cell is the network's answer.

![First-layer weights](figures/receptive_fields.png)

These are the input weights of the 16 hidden units that changed most, laid out as 8×8 images. Row one is the random initialisation, row two after training, row three the difference. The third row shows stroke-like patterns: these hidden units have become sensitive to light or dark at particular positions.

---

## 9. Removing weight transport

Section 0 said that the least brain-like part of backprop is sending errors back through the transpose of the forward weights. Our feedback also uses $W_1^\top$, so we can ask directly: **what if the feedback path does not know $W_1$?**

`causal_pc.py` has three feedback modes (`--feedback-mode`). They replace only the $W_1^\top$ inside the feedback formula $f_{t+1}$, the purple dashed path in the architecture diagram; the forward weights $W_0$ and $W_1$ are the same in all three modes and keep learning as usual:

| Mode | Feedback matrix | Validation accuracy after 60 epochs |
|:--|:--|--:|
| tied | the current $W_1^\top$ at every step | 92.2% |
| frozen | a copy of the **initial** $W_1^\top$, never updated | 92.2% |
| random | a random direction unrelated to $W_1$, matched only in size | 91.4% |

In the learning curves of section 8, frozen sits almost on top of tied. Random learns much more slowly at first but reaches 91.4% by epoch 60. So on this small network, **the feedback path does not need exact knowledge of the forward weights to learn**. This agrees with work such as feedback alignment, though we only ran one seed on one small network and cannot generalise from it.

---

## 10. The contest: where the time goes

The [contest](contest.md) asks you to start from the same initial weights, train for 100 epochs with **exactly the same rule**, and be as fast as possible. After this tutorial you should be able to see where the reference spends its time:

- **Eligibility dominates.** Every step, every sample and every synapse updates $p$ and $\lambda$. The first layer alone is 64 samples × 65 inputs (bias included) × 32 hidden units, about 130,000 numbers, each touched several times per step, times 32 steps, 17 batches per epoch and 100 epochs.
- **Some things never change.** Ask yourself: does encoding the same image into spikes ever give a different result?
- **Python loops are slow.** The reference keeps the time loop in Python so that it reads clearly.
- **Memory layout matters.** The same computation can differ in speed several times over depending on how the data is laid out.

How correctness is checked and how to submit are in the [contest rules](contest.md).

---

## Appendix: glossary

| English | 中文 | In one line |
|:--|:--|:--|
| backpropagation (BP) | 反向傳播 | Send the error back from the output, layer by layer, to get each weight's gradient |
| gradient | 梯度 | How much the loss changes when a weight goes up a little |
| predictive coding (PC) | 預測編碼 | Each layer predicts the next one's activity and learns from the prediction error |
| prediction error | 預測誤差 | Actual state minus prediction |
| energy | 能量 | Sum of all squared prediction errors |
| integrate-and-fire (IF) neuron | 積分放電神經元 | Accumulates charge and fires a spike at threshold |
| soft reset | 軟重置 | Subtract the threshold after a spike instead of resetting to zero |
| rate coding | 頻率編碼 | A spike count over a time window stands for a number |
| surrogate gradient | surrogate 斜率 | A smooth curve used in learning in place of the step function's slope |
| trace | trace | A spike train after low-pass filtering |
| eligibility trace | eligibility | What each synapse remembers about how much its weight affects the output |
| weight transport | weight transport | The problem that sending errors back needs the forward weights |
