# From backprop to a causal PC-SNN

[中文版](tutorial.zh.md) · [Full derivations](causal_pc_math.md) · [Contest rules](contest.md)

This tutorial starts from an ordinary feed-forward network and adds prediction errors, spikes and time, in that order, ending at the causal PC-SNN used in the contest. Section 1 starts from what a gradient is, so no prior knowledge of backpropagation is needed. Every figure is computed from the real code and data by [`make_figures.py`](../make_figures.py); rerun it after changing the code to update them.

All sections use sklearn's `digits`: 1,797 handwritten digits of 8×8 pixels with brightness between 0 and 1. The task is to classify each image as 0 to 9.

---

## 0. Motivation: three problems with backprop

Almost every neural network today learns with **backpropagation** (BP). BP works well, but as a model of how the brain learns it has three parts that are hard to map onto neurons:

1. **It runs backwards in time.** BP first runs the whole computation forward, then sends the error back from the output to the input. Neurons have no corresponding rewind phase.
2. **Updates need non-local information.** A synapse's update depends on the output error after it has been transformed through every layer in between, not only on the activity of the two neurons at that synapse.
3. **The backward path uses the forward weights.** Sending the error back means multiplying by the transpose of the forward weights, so the backward path must know their values. This is the **weight transport problem**.

**Predictive coding** (PC) is a family of models that addresses these problems. Each layer predicts the activity it will receive, and learning uses only local prediction errors. The target model of this tutorial is a PC network that runs on spikes and only computes forward in time.

---

## 1. An ordinary network and backprop

### Forward pass

The network is `64 → 32 → 10`: 64 pixels, 32 hidden units and 10 outputs, one per digit. Every layer computes the same thing:

```math
z = a_{\text{previous}} W + b,\qquad a = f(z)
```

$`W`$ is the weight matrix, $`b`$ the bias and $`f`$ the activation function. The hidden layer uses ReLU, $`f(z)=\max(0,z)`$; the output layer has no activation. The predicted class is the largest output.

### Gradients

The **loss** measures how far the output is from the target; here it is the squared error

```math
L = \tfrac12 \sum_k (\text{output}_k - \text{target}_k)^2
```

The target is one-hot: 1 for the correct digit and 0 everywhere else.

Training changes the weights so that $`L`$ goes down. The **gradient** $`\partial L / \partial w`$ is the rate at which the loss changes when the weight goes up a little: a positive gradient means the weight should go down, a negative one that it should go up. Each update therefore takes a small step against the gradient:

```math
w \leftarrow w - \eta\,\frac{\partial L}{\partial w}
```

The learning rate $`\eta`$ sets the step size. This is **gradient descent**.

### Backprop: the chain rule, layer by layer

An output weight affects the loss directly, so its gradient is easy. A hidden weight first changes a hidden unit, which changes the outputs, which change the loss. By the **chain rule**, the derivatives of these stages multiply:

```math
\frac{\partial L}{\partial w_{\text{hidden}}} =
\frac{\partial L}{\partial \text{output}}\cdot
\frac{\partial \text{output}}{\partial \text{hidden}}\cdot
\frac{\partial \text{hidden}}{\partial w_{\text{hidden}}}
```

Backprop evaluates this product from the output end, one layer at a time. The middle factor, $`\partial\,\text{output}/\partial\,\text{hidden}`$, is the forward weight $`W_1`$, so the error travels back through $`W_1^\top`$. This is the weight transport from point 3 of section 0.

`mlp.py` implements this by hand in NumPy. After 150 epochs it reaches **96.94%** test accuracy, the baseline for the following sections.

---

## 2. Continuous predictive coding (PC)

### Each layer predicts the next

PC does not compute gradients directly. Instead, it treats each layer's **state** $`s_l`$ as a variable that can be adjusted, and predicts each layer from the state of the layer before:

```math
\mu_l = f(s_{l-1} W_l + b_l),\qquad e_l = s_l - \mu_l
```

$`\mu_l`$ is the previous layer's prediction of this layer, and $`e_l`$ is the **prediction error**. Half the sum of all squared errors is the **energy**:

```math
E = \tfrac12 \sum_l \|e_l\|^2
```

### Four steps per training batch

1. **Forward initialisation**: compute the network once as usual and use that as the starting state.
2. **Clamp both ends**: fix the input layer to the image and the output layer to the correct answer.
3. **Relax the hidden states**: with the weights fixed, move the hidden states down the energy for a few dozen steps. The update has two terms: the layer's own prediction error pulls the state back towards the previous layer's prediction, and the next layer's error pushes it in the direction that reduces that error.
4. **Update weights locally**: after relaxation, each layer updates its weights from **its own** error and **its own** input. No signal from other layers is needed.

![PC energy and its similarity to backprop](figures/pc_vs_bp.png)

**Left**: during relaxation the energy drops quickly and is nearly flat after about ten steps. The reference code uses 30.

**Right**: cosine similarity between the PC weight update and the backprop gradient (1 means the same direction). After one or two relaxation steps the two are almost identical. At equilibrium the first layer is still at 0.99 and the second is about 0.91. **The PC update is not backprop, but it points in a very similar direction**, using only local information.

`pc.py` implements this version. From the same initial weights and 150 epochs it reaches **93.89%** test accuracy, against 96.94% for backprop.

---

## 3. Spikes: the integrate-and-fire (IF) neuron

Biological neurons communicate with **spikes**: the membrane voltage builds up to a threshold, the neuron fires, and the voltage resets. We use the simplest such model, the **integrate-and-fire** (IF) neuron:

```math
u_t = v_t + q_t,\qquad s_t = \mathbf 1[u_t \ge 1],\qquad v_{t+1} = u_t - s_t
```

- $`q_t`$ is the charge received this step; $`u_t`$ is the voltage after adding it, before any reset.
- When the voltage reaches the threshold 1, the neuron fires: $`s_t=1`$.
- Firing **subtracts 1** instead of setting the voltage to zero, so leftover charge carries into the next step. This is a **soft reset**.
- There is no leak: without a spike, the voltage stays where it is.

![One IF neuron](figures/if_neuron.png)

**Left**: with 0.3125 of charge every step, the voltage rises step by step, fires when it reaches 1 (red dots) and loses 1. **Right**: the number of spikes in 32 steps is close to charge × 32, so **a spike count can represent a number**. This is called **rate coding**.

### Input encoding

The input layer has 64 IF neurons, one per pixel. Each step, each one receives $`0.5\times`$ its pixel's brightness. The brightest pixels fire about every other step; black pixels never fire.

![Pixels to spikes](figures/input_encoding.png)

The middle panel is a raster plot of the 64 pixels over 32 steps: each row is a pixel and each dot a spike. The right panel puts each pixel's spike count back into the 8×8 grid, which nearly reproduces the original image.

---

## 4. Spikes are not differentiable: the surrogate slope

Gradient learning needs to know how much the result changes when a weight changes a little. But firing is a **step function**: at a voltage of 0.99 the neuron does not fire, at 1 it does.

![Step function and surrogate slope](figures/surrogate.png)

**Left**: spike as a function of voltage. Its slope is 0 everywhere except at the threshold, where it is infinite, so it cannot be used for gradients directly.

The usual fix is a **surrogate slope**, which spikingjelly also uses. **The forward pass still uses the real, hard step**, while learning uses the smooth curve on the right as the slope:

```math
g(u) = \frac{0.5}{\left(1 + |u-1|/0.5\right)^2}
```

The closer the voltage is to threshold, the larger $`g`$ is, meaning a small weight change is more likely to change whether the neuron fires. Far from threshold, $`g`$ is small.

---

## 5. Adding time: low-pass traces and teacher spikes

Spikes are discrete, so subtracting them directly gives a very jumpy signal. Each spike train is therefore passed through a **low-pass filter** to get a smoother **trace**:

```math
z_t = (1-\alpha)\,z_{t-1} + \alpha\,s_t,\qquad \alpha = 1 - e^{-1/2} \approx 0.39
```

Each step keeps about 61% of the old value and adds the new spike.

During training, the correct class receives a **teacher spike** at steps 3, 7, 11, …, 31, and the other classes receive none. The output error is the low-passed difference between the teacher and the actual output:

![Traces and the output error](figures/trace.png)

The top two rows are the spikes and traces of the teacher and of one output neuron. The bottom row is the error: green means too few spikes, red means too many.

---

## 6. The causal PC-SNN

The causal PC-SNN combines PC from section 2 with the spikes of sections 3–5. One training batch is 64 images, and each runs for 32 time steps. The diagram shows one time step:

![Architecture](figures/architecture.png)

**Each layer is one column, and every column has the same three parts**, matching PC in section 2:

- **State** (green triangle, bottom): the layer's actual activity.
- **Prediction** (blue triangle, top): the charge sent from the previous layer (closer to the input) through the weights. This is $`\mu`$ from section 2.
- **Error** (red circle, left): low-pass(state − prediction). The state reaches the error through an **excitatory** connection (ending in a dot) and the prediction through an **inhibitory** one (ending in a flat bar).

The diagram uses three kinds of connection: a dot is excitatory (a $`+`$ in the formula), a flat bar is inhibitory (a $`-`$), and a plain arrowhead is a weight matrix whose entries can have either sign. The dots and bars show **the sign of a term in the equations**, not cell types: the weight matrices contain both signs, so this model does not obey Dale's law (all outgoing synapses of a neuron sharing one sign).

Each triangle stands for a population of IF neurons. Layer by layer:

| | State | Prediction | Error |
|:--|:--|:--|:--|
| Layer 0: input (64) | $`a_t`$, clamped to the image's spikes | none | none |
| Layer 1: hidden (32) | $`h_t`$ (also called the hidden representation), gets **the same charge as the prediction, plus feedback** | $`\hat h_t`$, gets only $`a_t W_0 + b_0`$ | $`e^h_t`$ |
| Layer 2: output (10) | $`y_t`$, clamped to the teacher spikes | $`\hat y_t`$, gets $`h_t W_1 + b_1`$ | $`e^y_t`$ |

What travels up to the next layer is the **state**: the output layer reads $`h_t`$, not $`\hat h_t`$. The output layer's prediction $`\hat y_t`$ is the network's ordinary output; during training the output state is clamped to the teacher, so the output error is "teacher − output". Adding another hidden layer means **inserting one more column like layer 1**: blue, green and red.

- **Learning** (gold dashed arrows, $`\Delta W`$): each arrow points from an error to the weights it updates. Each weight learns only from the error of the layer it predicts: $`\Delta W_0 \propto e^h_t\,\lambda^0_t`$ and $`\Delta W_1 \propto e^y_t\,\lambda^1_t`$. $`\lambda`$ is the eligibility from section 7. $`W_0`$ is **one matrix shared** by the hidden prediction and the hidden state, so $`\Delta W_0`$ has two arrows: one update changes both connections. (The eligibility uses the prediction neurons' voltage, because the prediction is the term of the error that the weights affect directly.)
- **Feedback** $`f_{t+1}`$ (purple dashed arrows) has two sources: the error of the next layer (closer to the output), sent back through $`W_1^\top`$, and the layer's own hidden error, which pulls the state back towards the prediction through an inhibitory connection (factor 0.25). It is computed on this step and added to the hidden state's charge **on the next step**:

```math
f_{t+1} = \mathrm{clip}_{[-0.5,\,0.5]}\left(8\,(e^y_t \odot g^y_t)\,W_1^\top - 0.25\,e^h_t\right),
\qquad
\text{charge of } h_{t+1} = a_{t+1} W_0 + b_0 + f_{t+1}
```

The output error times the output neurons' surrogate slope $`g^y_t`$ goes back through $`W_1^\top`$ to the hidden layer, is multiplied by 8, has 0.25 × the hidden error subtracted, and is clipped to ±0.5. There is no feedback on the first step, $`f_0 = 0`$. So the charges of $`h_t`$ and $`\hat h_t`$ differ only by $`f_t`$, and the hidden error $`e^h_t`$ measures how far the feedback has moved the hidden layer away from the prediction.

Compared with section 2: the hidden prediction corresponds to PC's $`\mu`$, and the hidden representation to the state $`s`$ that the next layer's error moves; their difference is the prediction error $`e`$. The difference is that continuous PC relaxes to equilibrium at a fixed point in time, while this network **computes forward one step at a time, and feedback only affects later steps**. Spikes that were already sent are never changed. That is what *causal* means here.

### At inference, one feed-forward chain is left

![Inference architecture](figures/inference.png)

At inference the teacher, the feedback and learning are all switched off; the figure draws those parts as dashed grey. With no feedback, $`f_t = 0`$, so the hidden state receives the same charge as the prediction, the two hidden IF populations fire identically, and only one of them needs to run. What remains is an ordinary feed-forward spiking network: 64 input IF → 32 hidden IF → 10 output IF. After 32 steps, the output that fired most is the answer; ties go to the smaller index.

The error units, the feedback and the second hidden population are **needed only for learning**. A trained network can run as a plain feed-forward SNN on any hardware that supports this kind of IF neuron.

![One sample before training](figures/rasters_untrained.png)

This is one sample (a 3) **before training**. Red circles in the top right mark where the representation differs from the prediction, that is, the effect of the feedback. Bottom left are the output spikes: the correct class 3 fires little, while classes 4 and 6 fire more. Bottom right shows the errors: class 3's error stays positive (should fire more) and class 4's negative (should fire less).

---

## 7. Eligibility: a synapse's accumulated effect

The surrogate slope from section 4 only describes whether a change in voltage at this step would change the spike. But an IF neuron's voltage **accumulates**: charge sent through a synapse at step 5 may only cause a spike at step 9. Each synapse therefore keeps track of how much its weight has moved the membrane voltage so far. This quantity is its **eligibility**.

For each synapse $`i\to j`$, every step does three things (derived in [section 3 of the notes](causal_pc_math.md#eligibility)):

1. **Add the charge**: $`d = p + a_i`$, where $`p`$ is the weight's earlier effect on the voltage and $`a_i`$ is whether the presynaptic neuron fired this step.
2. **Convert it to an effect on firing**: $`k = g(u_j)\,d`$, using the surrogate slope.
3. **Reset**: $`p \leftarrow d - k`$. A spike subtracts the threshold, so the weight's effect on the voltage also loses the part that the spike removed.

$`k`$ is then low-passed like the errors, giving the eligibility trace $`\lambda`$. The weight's gradient is the sum over steps of $`-\,\text{error}\times\lambda`$.

![Eligibility of one synapse](figures/eligibility.png)

This follows the synapse "hidden unit 8 → output class 3" in the sample above. First, what it should learn: hidden unit 8 is the hidden neuron this 3 makes fire the most. Before training the weights are random, so its response to this 3 is luck; but when it fires, output 3 fires too little (the teacher wants 8 spikes) while outputs 4 and 6 fire too much. So 8 → 3 should grow, and 8 → 4 and 8 → 6 should shrink. The four rows show how the eligibility works out, step by step, how much 8 → 3 should grow:

- **Row 1**: presynaptic spikes, when hidden unit 8 fires.
- **Row 2**: output neuron 3's voltage (orange) and the surrogate slope (grey). The slope is large only when the voltage is near 1.
- **Row 3**: $`p`$ keeps growing, because this output neuron's voltage mostly stays far from threshold, so the slope is small and $`p`$ is barely reduced. The eligibility $`\lambda`$ rises clearly only when the slope is large.
- **Row 4**: each step's contribution to the gradient. Green means this step **increases** the weight: class 3 fires too little and this synapse can make it fire more. Red means it **decreases** the weight: the output already fires more than the teacher.

Summing all 32 steps and dividing by (samples × 32) gives this batch's gradient for this weight. The computation **runs forward in time only**: each step's result is added as it comes, and no history needs to be stored and replayed backwards.

---

## 8. Training results

Seed 42, learning rate 1.0, batches of 64, 60 epochs:

![Learning curves](figures/learning_curves.png)

The blue line (tied) is the standard version, with feedback through the current $`W_1^\top`$: 92.2% validation accuracy after 60 epochs. The green and red lines are the comparisons in section 9.

![The same sample after training](figures/rasters_trained.png)

The same sample after training: almost only class 3 fires in the output layer, close to the teacher's spike times. Other classes fire once or twice at most.

![Confusion matrix and output spikes](figures/confusion.png)

**Left**: the confusion matrix on the 360 validation images; the diagonal is correct. The most common error is an 8 classified as a 4 or a 0. **Right**: for one image of each digit, the spike count of each of the 10 output neurons; the darkest cell is the network's answer.

![First-layer weights](figures/receptive_fields.png)

The input weights of the 16 hidden units that changed most, laid out as 8×8 images. Row one is the random initialisation, row two after training, row three the difference. The differences form stroke-like patterns: these hidden units have become sensitive to light or dark at particular positions.

---

## 9. Removing weight transport

Section 0 noted that backprop needs the transpose of the forward weights to send errors back. Our feedback also uses $`W_1^\top`$, so we can test directly whether the network still learns when the feedback path does not use $`W_1`$.

`causal_pc.py` has three feedback modes (`--feedback-mode`). They replace only the $`W_1^\top`$ inside the feedback formula $`f_{t+1}`$, the purple dashed path in the architecture diagram; the forward weights $`W_0`$ and $`W_1`$ are the same in all three modes and keep learning as usual:

| Mode | Feedback matrix | Validation accuracy after 60 epochs |
|:--|:--|--:|
| tied | the current $`W_1^\top`$ at every step | 92.2% |
| frozen | a copy of the **initial** $`W_1^\top`$, never updated | 92.2% |
| random | a random direction unrelated to $`W_1`$, matched only in size | 91.4% |

In the learning curves of section 8, frozen sits almost on top of tied. Random learns much more slowly at first and reaches 91.4% by epoch 60. On this small network, **the feedback path does not need exact forward weights to learn**, in line with work such as feedback alignment. This is one seed on one small network, though, and does not generalise on its own.

---

## 10. The contest: where the time goes

The [contest](contest.md) asks you to start from the same initial weights, train for 100 epochs with **exactly the same rule**, and finish as fast as possible. The reference spends its time mainly in these places:

- **Eligibility dominates the computation.** Every step, every sample and every synapse updates $`p`$ and $`\lambda`$. The first layer alone is 64 samples × 65 inputs (bias included) × 32 hidden units, about 130,000 numbers, each touched several times per step, times 32 steps, 17 batches per epoch and 100 epochs.
- **Some results never change.** The input spikes depend only on the image, not on the weights. The rules allow reusing values computed within one run, but not saving them across runs.
- **Python loops are slow.** The reference keeps the time loop in Python for readability.
- **Memory layout matters.** The same computation can differ in speed several times over depending on how the data is laid out.

How correctness is checked and how to submit are in the [contest rules](contest.md).

---

## Appendix: glossary

| English | 中文 | In one line |
|:--|:--|:--|
| backpropagation (BP) | 反向傳播 | Send the error back from the output, layer by layer, to get each weight's gradient |
| gradient | 梯度 | The rate at which the loss changes when a weight goes up a little |
| predictive coding (PC) | 預測編碼 | Each layer predicts the next one's activity and learns from the prediction error |
| prediction error | 預測誤差 | Actual state minus prediction |
| energy | 能量 | Half the sum of all squared prediction errors |
| integrate-and-fire (IF) neuron | 積分放電神經元 | Accumulates charge and fires a spike at threshold |
| soft reset | 軟重置 | Subtract the threshold after a spike instead of resetting to zero |
| rate coding | 頻率編碼 | A spike count over a time window stands for a number |
| surrogate gradient | surrogate 斜率 | A smooth curve used in learning in place of the step function's slope |
| trace | trace | A spike train after low-pass filtering |
| eligibility trace | eligibility | The accumulated effect of a synapse's weight on the postsynaptic neuron's firing |
| weight transport | weight transport | The problem that sending errors back needs the forward weights |
