//! The network: its parameters, a chunk's gradients (with the buffers a
//! thread reuses for them), and free inference.

use crate::*;

/// The network's parameters: weight_0 (n_in x n_hidden) and bias_0, then
/// weight_1 (n_hidden x n_out) and bias_1, as the input file gives them.
pub(crate) struct Model {
    pub(crate) n_in: usize,
    pub(crate) n_hidden: usize,
    pub(crate) n_out: usize,
    pub(crate) weight_0: Vec<Real>,
    pub(crate) bias_0: Vec<Real>,
    pub(crate) weight_1: Vec<Real>,
    pub(crate) bias_1: Vec<Real>,
    version: u64, // counts SGD steps, so a Workspace knows when its copies of W1 are stale
}

impl Model {
    pub(crate) fn from(arrays: &HashMap<String, Array>) -> Self {
        let get = |key: &str| match arrays.get(key) {
            Some(array) => array,
            None => fail(&format!("missing {key}")),
        };
        let (w0, w1) = (get("weight_0"), get("weight_1"));
        Model {
            n_in: w0.shape[0],
            n_hidden: w0.shape[1],
            n_out: w1.shape[1],
            weight_0: w0.data.clone(),
            bias_0: get("bias_0").data.clone(),
            weight_1: w1.data.clone(),
            bias_1: get("bias_1").data.clone(),
            version: 0,
        }
    }

    /// One SGD step on both layers with gradient sums over `scale` sample-steps.
    pub(crate) fn update(&mut self, gradient_0: &[Real], gradient_1: &[Real], scale: Real) {
        sgd_step(&mut self.weight_0, &mut self.bias_0, gradient_0, scale);
        sgd_step(&mut self.weight_1, &mut self.bias_1, gradient_1, scale);
        self.version += 1;
    }

    /// Run some samples of one batch (a chunk; see train.rs) through time, one
    /// sample after another (two side by side with NEON); the weights stay
    /// fixed for the whole batch, so the samples are independent. Returns the
    /// PC energy (0 unless `with_energy`) and the two layers' gradient sums,
    /// all summed over samples and steps (not yet divided by n * STEPS), so
    /// the chunks of a batch can be added.
    pub(crate) fn loss_and_gradients<'w>(&self, grouping: &Grouping, samples: &[usize], target: &[Real], workspace: &'w mut Workspace,
                              with_energy: bool) -> (Real, &'w [Real], &'w [Real]) {
        let (ni, nh, no) = (self.n_in, self.n_hidden, self.n_out);
        let Workspace {
            reverse, neon, groups, weights_version, weight_1t, weight_1p, samples: state, input_eligibility, hidden_gradient,
            column_gradient,
        } = workspace;
        groups.reset(grouping, samples, &self.weight_0, &self.bias_0);
        let width = nh.div_ceil(HIDDEN_BLOCK) * HIDDEN_BLOCK;
        let out_width = no.div_ceil(CHARGE_BLOCK) * CHARGE_BLOCK;
        // The padded and transposed copies of W1 change only with the
        // weights: rebuilt once per SGD step per thread, not every chunk.
        if *weights_version != Some(self.version) {
            *weights_version = Some(self.version);
            let weight_1p = zeroed(weight_1p, (nh + 1) * out_width);
            let rows = self.weight_1.chunks_exact(no).chain(std::iter::once(&self.bias_1[..]));
            for (padded, row) in weight_1p.chunks_exact_mut(out_width).zip(rows) {
                padded[..no].copy_from_slice(row);
            }
            let weight_1t = zeroed(weight_1t, no * width);
            for (i, row) in self.weight_1.chunks_exact(no).enumerate() {
                for (o, &w) in row.iter().enumerate() {
                    weight_1t[o * width + i] = w;
                }
            }
        }
        input_eligibility.reset(ni, nh);
        let hidden_gradient = zeroed(hidden_gradient, (nh + 1) * no);
        let neon = *neon && cfg!(target_arch = "aarch64") && size_of::<Real>() == 4;
        let columns = neon && *reverse && width == HIDDEN_BLOCK; // layer 1 by output column (SampleState::backward)
        let column_gradient = zeroed(column_gradient, if columns { out_width * COLUMN } else { 0 });
        let layers = Layers { nh, no, width, out_width, alpha: alpha(), neon, weight_1p, weight_1t };
        let mut energy = 0.0;
        let [first, second] = state;
        let n = target.len() / no;
        let mut k = 0;
        while k < n {
            let a = groups.sample(grouping, k);
            if neon && k + 1 < n {
                // Two samples, their steps interleaved phase by phase: neither
                // waits for the other, so each fills the other's latency (from
                // pan-jia-cheng's entry). Their gradients are added in sample
                // order, as one at a time.
                let b = groups.sample(grouping, k + 1);
                first.start(&layers, &a, &target[k * no..(k + 1) * no]);
                second.start(&layers, &b, &target[(k + 1) * no..(k + 2) * no]);
                for t in 0..STEPS {
                    first.hidden(&layers, &a, t);
                    second.hidden(&layers, &b, t);
                    let (sending_a, sending_b) = (first.output(&layers, t), second.output(&layers, t));
                    first.feedback(&layers, sending_a);
                    second.feedback(&layers, sending_b);
                }
                energy += first.backward(&layers, &a, *reverse, with_energy, input_eligibility, hidden_gradient, column_gradient);
                energy += second.backward(&layers, &b, *reverse, with_energy, input_eligibility, hidden_gradient, column_gradient);
                k += 2;
                continue;
            }
            first.start(&layers, &a, &target[k * no..(k + 1) * no]);
            for t in 0..STEPS {
                first.hidden(&layers, &a, t);
                let sending = first.output(&layers, t);
                first.feedback(&layers, sending);
            }
            energy += first.backward(&layers, &a, *reverse, with_energy, input_eligibility, hidden_gradient, column_gradient);
            k += 1;
        }
        if columns {
            // Layer 1 was summed by output column: the hidden rows, then the bias.
            for (o, column) in column_gradient.chunks_exact(COLUMN).take(no).enumerate() {
                for j in 0..nh {
                    hidden_gradient[j * no + o] = column[j];
                }
                hidden_gradient[nh * no + o] = column[HIDDEN_BLOCK];
            }
        }
        (energy, &input_eligibility.gradient, hidden_gradient)
    }

    /// Free inference: no teacher, no feedback. Output spike counts over 32 steps.
    pub(crate) fn spike_counts(&self, x: &[Real]) -> Vec<Real> {
        let (ni, nh, no) = (self.n_in, self.n_hidden, self.n_out);
        let n = x.len() / ni;
        let input_charge: Vec<Real> = x.iter().map(|p| INPUT_GAIN * p).collect();
        let zeros = |size| vec![0.0; size];
        let (mut v_in, mut u_in, mut inputs) = (zeros(n * ni), zeros(n * ni), zeros(n * ni));
        let (mut v_hid, mut u_hid, mut hidden) = (zeros(n * nh), zeros(n * nh), zeros(n * nh));
        let (mut v_out, mut u_out, mut outputs) = (zeros(n * no), zeros(n * no), zeros(n * no));
        let (mut hidden_charge, mut out_charge, mut counts) = (zeros(n * nh), zeros(n * no), zeros(n * no));
        for _ in 0..STEPS {
            if_step(&mut v_in, &input_charge, &mut u_in, &mut inputs);
            weighted_sum(&inputs, &self.weight_0, &self.bias_0, &mut hidden_charge, ni);
            if_step(&mut v_hid, &hidden_charge, &mut u_hid, &mut hidden);
            weighted_sum(&hidden, &self.weight_1, &self.bias_1, &mut out_charge, nh);
            if_step(&mut v_out, &out_charge, &mut u_out, &mut outputs);
            for (c, s) in counts.iter_mut().zip(&outputs) {
                *c += s;
            }
        }
        counts
    }

    /// Class with the most output spikes; ties (and silence) go to the smallest index.
    /// Samples are independent, so the threads each take a contiguous part.
    pub(crate) fn predict(&self, x: &[Real]) -> Vec<Real> {
        let n = x.len() / self.n_in;
        let part = n.div_ceil(threads()).max(1) * self.n_in;
        let counts: Vec<Real> = thread::scope(|scope| {
            let parts: Vec<_> = x.chunks(part).map(|x| scope.spawn(move || self.spike_counts(x))).collect();
            parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
        });
        counts
            .chunks(self.n_out)
            .map(|row| {
                let mut best = 0;
                for o in 1..row.len() {
                    if row[o] > row[best] {
                        best = o;
                    }
                }
                best as Real
            })
            .collect()
    }

    pub(crate) fn save(&self, out: &mut String, prefix: &str) {
        let (ni, nh, no) = (self.n_in, self.n_hidden, self.n_out);
        save_array(out, &format!("{prefix}weight_0"), &[ni, nh], &self.weight_0, false);
        save_array(out, &format!("{prefix}bias_0"), &[nh], &self.bias_0, false);
        save_array(out, &format!("{prefix}weight_1"), &[nh, no], &self.weight_1, false);
        save_array(out, &format!("{prefix}bias_1"), &[no], &self.bias_1, false);
    }
}

/// Buffers for training, allocated once and reused. The batch's input groups
/// plus the state of the samples being run: samples run one at a time
/// through all 32 steps (two side by side with NEON), so that state (about
/// 16 KB each) stays in L1 cache instead of the whole batch's being swept
/// every step.
#[derive(Default)]
pub(crate) struct Workspace {
    pub(crate) reverse: bool, // eligibility in reverse mode (not causal), the CPU default; see History::reverse
    pub(crate) neon: bool,    // the hand-written NEON steps (neon.rs) instead of the portable loops; see neon_mode
    pub(crate) groups: InputGroups,
    pub(crate) weights_version: Option<u64>, // the Model::version weight_1t and weight_1p were made from
    pub(crate) weight_1t: Vec<Real>, // weight_1 transposed, n_out x hidden width (padded to HIDDEN_BLOCK), for the feedback
    pub(crate) weight_1p: Vec<Real>, // weight_1 then bias_1, rows padded with zeros to a multiple of CHARGE_BLOCK, for the output charge
    pub(crate) samples: [SampleState; 2],
    pub(crate) input_eligibility: InputEligibility,
    pub(crate) hidden_gradient: Vec<Real>, // layer 1, (n_hidden + 1) x n_out
    pub(crate) column_gradient: Vec<Real>, // layer 1 with NEON in reverse mode, by output column; see neon::output_columns
}
