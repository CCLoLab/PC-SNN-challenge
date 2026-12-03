// The causal PC-SNN on one sample, in plain JavaScript: a port of
// CausalPC.loss_and_gradients in causal_pc.py with the same steps in the same
// order, in float64, so the introduction shows what the real network does.
// test_site.py runs it in Node and compares it with the Python reference.
(function (root) {
  "use strict";
  const STEPS = 32;
  const ALPHA = 1 - Math.exp(-0.5);  // low-pass of errors and eligibility
  const INPUT_GAIN = 0.5, TEACHER_EVERY = 4, GAIN = 8, LEAK = 0.25, CLIP = 0.5;
  const slope = (u) => 0.5 / (1 + Math.abs(u - 1) / 0.5) ** 2;

  // One digit per class from inputs.npz x_val, brightness 0-16.
  const DIGITS = [
    [0,0,0,9,13,3,0,0,0,0,8,15,12,15,2,0,0,0,12,8,0,15,4,0,0,3,13,0,0,10,7,0,0,8,9,0,0,13,7,0,0,2,16,4,7,16,5,0,0,0,14,14,16,15,1,0,0,0,1,12,14,4,0,0],
    [0,0,11,10,0,0,0,0,0,0,13,15,0,0,0,0,0,0,12,16,5,0,0,0,0,1,15,16,5,0,0,0,0,0,3,13,10,0,0,0,0,0,0,10,14,0,0,0,0,0,5,11,16,9,5,1,0,0,12,16,16,16,16,12],
    [0,2,13,16,12,0,0,0,0,9,15,10,16,3,0,0,0,5,7,5,16,3,0,0,0,0,0,10,14,0,0,0,0,0,5,16,7,0,0,0,0,0,14,16,1,3,7,1,0,3,16,12,10,16,11,1,0,0,13,16,13,7,1,0],
    [0,0,6,12,16,10,0,0,0,4,15,8,12,14,0,0,0,0,0,0,13,8,0,0,0,0,0,6,14,1,0,0,0,0,0,5,15,8,0,0,0,0,0,0,2,15,5,0,0,0,1,4,5,15,8,0,0,0,5,16,14,9,1,0],
    [0,0,0,8,13,0,0,0,0,0,1,16,16,0,0,0,0,0,7,16,16,0,0,0,0,1,15,16,16,0,0,0,0,6,16,15,16,9,2,0,0,6,15,16,16,16,11,0,0,0,0,11,16,0,0,0,0,0,0,10,14,0,0,0],
    [0,1,7,15,16,16,14,0,0,10,16,11,6,3,1,0,0,7,16,16,12,0,0,0,0,8,16,12,16,4,0,0,0,1,4,0,13,8,0,0,0,0,0,0,15,8,0,0,0,0,0,7,16,2,0,0,0,0,13,15,5,0,0,0],
    [0,0,0,14,4,0,0,0,0,0,6,13,1,0,0,0,0,0,15,4,0,0,0,0,0,4,16,7,4,2,0,0,0,8,16,11,9,15,5,0,0,5,14,1,0,10,9,0,0,0,11,12,5,13,5,0,0,0,1,13,16,9,0,0],
    [0,0,3,15,16,16,5,0,0,0,10,12,10,16,6,0,0,2,15,2,3,16,1,0,0,0,2,3,10,13,2,0,0,0,3,16,16,16,10,0,0,0,0,12,13,7,1,0,0,0,1,16,6,0,0,0,0,0,5,14,2,0,0,0],
    [0,0,3,13,15,5,0,0,0,1,15,13,10,15,0,0,0,2,16,3,2,9,0,0,0,0,12,13,14,7,0,0,0,0,10,16,9,0,0,0,0,1,16,4,9,11,1,0,0,0,15,3,0,8,8,0,0,0,3,12,15,12,7,0],
    [0,0,8,14,12,3,0,0,0,6,16,6,14,14,0,0,0,6,13,0,8,14,0,0,0,2,14,14,14,16,3,0,0,0,2,4,6,16,5,0,0,0,0,0,0,16,5,0,0,0,0,0,5,16,3,0,0,0,7,16,16,8,0,0],
  ];

  // One training pass of one sample through time: pixels in 0..1, label 0..9.
  // model: {w0, b0, w1, b1} as flat row-major arrays, weights (pre, post).
  // Returns per-step records and dw1, the hidden-to-output weight gradient
  // (gradient sum / 32, as CausalPC returns it for a batch of one).
  function simulate(model, pixels, label) {
    const { w0, b0, w1, b1 } = model;
    const NH = b0.length, NO = b1.length, NI = w0.length / NH;
    const vIn = new Float64Array(NI), vPred = new Float64Array(NH), vRep = new Float64Array(NH);
    const vOut = new Float64Array(NO), eh = new Float64Array(NH), eo = new Float64Array(NO);
    let fb = new Float64Array(NH);
    // Eligibility of the hidden-to-output layer: (NH + 1) x NO, the last row is the bias.
    const V = new Float64Array((NH + 1) * NO), tr = new Float64Array((NH + 1) * NO);
    const grad = new Float64Array((NH + 1) * NO);
    const steps = [];

    // Each IF neuron: u_t = v_t + q_t, s_t = [u_t >= 1], v_{t+1} = u_t - s_t.
    // On the page, a_t is a hidden spike, u_t, g_t and e_t belong to an output.
    for (let t = 0; t < STEPS; t++) {
      const inputs = new Float64Array(NI);
      for (let i = 0; i < NI; i++) {
        const u = vIn[i] + INPUT_GAIN * pixels[i];   // u_t = v_t + 0.5 x
        inputs[i] = u >= 1 ? 1 : 0;                  // input spike s_t
        vIn[i] = u - inputs[i];                      // v_{t+1} = u_t - s_t
      }
      const predicted = new Float64Array(NH), hidden = new Float64Array(NH);
      for (let j = 0; j < NH; j++) {
        let charge = 0;                              // q^h_t = inputs W0 + b0
        for (let i = 0; i < NI; i++) charge += inputs[i] * w0[i * NH + j];
        charge += b0[j];
        const up = vPred[j] + charge;                // prediction: u_t = v_t + q^h_t
        predicted[j] = up >= 1 ? 1 : 0;              // hat h_t
        vPred[j] = up - predicted[j];
        const ur = vRep[j] + (charge + fb[j]);       // representation: u_t = v_t + q^h_t + f_t
        hidden[j] = ur >= 1 ? 1 : 0;                 // h_t, the a_t of the output synapses
        vRep[j] = ur - hidden[j];
      }
      const uOut = new Float64Array(NO), output = new Float64Array(NO);
      for (let k = 0; k < NO; k++) {
        let charge = 0;                              // q_t = h_t W1 + b1
        for (let j = 0; j < NH; j++) charge += hidden[j] * w1[j * NO + k];
        charge += b1[k];
        uOut[k] = vOut[k] + charge;                  // u_t = v_t + q_t, before the reset
        output[k] = uOut[k] >= 1 ? 1 : 0;            // s_t (output_t on the page)
        vOut[k] = uOut[k] - output[k];               // v_{t+1} = u_t - s_t, after the reset
      }
      const teaching = t % TEACHER_EVERY === TEACHER_EVERY - 1;
      // e^h_t = (1 - alpha) e^h_{t-1} + alpha (h_t - hat h_t)
      for (let j = 0; j < NH; j++) eh[j] += ALPHA * (hidden[j] - predicted[j] - eh[j]);
      const g = new Float64Array(NO);
      for (let k = 0; k < NO; k++) {
        const teacher = teaching && k === label ? 1 : 0;
        eo[k] += ALPHA * (teacher - output[k] - eo[k]);  // e_t = (1 - alpha) e_{t-1} + alpha (teacher_t - s_t)
        g[k] = slope(uOut[k]);                       // g_t = 0.5 / (1 + |u_t - 1| / 0.5)^2
      }
      // Eligibility of each synapse (V holds p, then d, then p again), then this
      // step's share of the gradient.
      const contribution = new Float64Array((NH + 1) * NO);
      for (let j = 0; j <= NH; j++) {
        const pre = j < NH ? hidden[j] : 1;          // a_t (1 for the bias)
        for (let k = 0; k < NO; k++) {
          const idx = j * NO + k;
          V[idx] += pre;                             // d_t = p_t + a_t
          const spike = V[idx] * g[k];               // k_t = g_t d_t
          V[idx] -= spike;                           // p_{t+1} = (1 - g_t) d_t
          tr[idx] += ALPHA * (spike - tr[idx]);      // lambda_t = (1 - alpha) lambda_{t-1} + alpha k_t
          contribution[idx] = eo[k] * tr[idx];       // e_t lambda_t
          grad[idx] -= contribution[idx];            // -sum_t e_t lambda_t
        }
      }
      // Feedback for the next step, through the current W1 transposed:
      // f_{t+1} = clip(8 (e_t * g_t) W1^T - 0.25 e^h_t, -0.5, 0.5)
      const next = new Float64Array(NH);
      for (let j = 0; j < NH; j++) {
        let message = 0;
        for (let k = 0; k < NO; k++) message += eo[k] * g[k] * w1[j * NO + k];
        next[j] = Math.min(Math.max(GAIN * message - LEAK * eh[j], -CLIP), CLIP);
      }
      fb = next;
      steps.push({ inputs, predicted, hidden, uOut, vOut: Float64Array.from(vOut), output, teaching,
                   error: Float64Array.from(eo), slope: g, trace: Float64Array.from(tr), contribution });
    }
    // dw1 = -(1/32) sum_t e_t lambda_t; the page's Delta W (learning rate 1) is -dw1.
    const dw1 = new Float64Array(NH * NO);
    for (let i = 0; i < NH * NO; i++) dw1[i] = grad[i] / STEPS;
    return { steps, dw1, NH, NO };
  }

  const api = { simulate, DIGITS, STEPS };
  root.PCSNN = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
