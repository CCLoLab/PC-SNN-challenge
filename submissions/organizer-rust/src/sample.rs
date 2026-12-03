//! One sample's 32 steps, forward and backward, and its state.

use crate::*;

/// A layer-1 gradient column with NEON: 32 hidden rows, the bias, padding.
pub(crate) const COLUMN: usize = HIDDEN_BLOCK + 4;

/// One sample's state through its 32 steps, padded with zero columns to a
/// multiple of HIDDEN_BLOCK (hidden) and CHARGE_BLOCK (output).
#[derive(Default)]
pub(crate) struct SampleState {
    v_pred: Vec<Real>,
    v_rep: Vec<Real>,
    hidden_fired: Vec<u32>, // this step's hidden spikes, bit j of word w for neuron 32 w + j
    v_out: Vec<Real>,
    u_out: Vec<Real>,
    output_spikes: Vec<Real>,
    out_charge: Vec<Real>,
    hidden_error: Vec<Real>,
    output_error: Vec<Real>,
    feedback: Vec<Real>,
    sent: Vec<Real>,
    message: Vec<Real>, // W1 @ sent, the hidden width
    target: Vec<Real>,  // the sample's target, zero in the padded columns
    hidden_history: History, // layer 0's postsynaptic slopes and errors
    output_history: History, // layer 1's
    hidden_trains: Vec<u32>, // each hidden neuron's spikes, bit t for step t (NEON: only built when needed)
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    spikes: Vec<u32>,        // with NEON: each step's hidden spike masks, STEPS x width / 32
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    hidden_charge: Vec<Real>,    // with NEON: every step's hidden charge, STEPS x width (neon::hidden_prepare)
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    hidden_predicted: Vec<Real>, // with NEON: every step's prediction spikes, 0.0 or 1.0, STEPS x width
}

/// What every sample of a batch reads: the sizes and the copies of W1.
pub(crate) struct Layers<'a> {
    pub(crate) nh: usize,
    pub(crate) no: usize,
    pub(crate) width: usize,     // nh padded to HIDDEN_BLOCK
    pub(crate) out_width: usize, // no padded to CHARGE_BLOCK
    pub(crate) alpha: Real,
    pub(crate) neon: bool,
    pub(crate) weight_1p: &'a [Real],
    pub(crate) weight_1t: &'a [Real],
}

impl SampleState {
    /// A new sample: zero state, its padded target and, with NEON, the
    /// prediction IF for all 32 steps (it sees no feedback, so it runs first;
    /// neon::hidden_prepare, from pan-jia-cheng's entry).
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
    pub(crate) fn start(&mut self, layers: &Layers, groups: &SampleGroups, target: &[Real]) {
        let (nh, no, width, out_width) = (layers.nh, layers.no, layers.width, layers.out_width);
        self.hidden_history.start(nh, HIDDEN_BLOCK, false);
        self.output_history.start(no, CHARGE_BLOCK, layers.neon); // NEON writes whole blocks, padding included
        zeroed(&mut self.hidden_trains, width);
        zeroed(&mut self.v_pred, width);
        zeroed(&mut self.v_rep, width);
        zeroed(&mut self.hidden_fired, width / 32);
        zeroed(&mut self.v_out, out_width);
        zeroed(&mut self.u_out, no);
        zeroed(&mut self.output_spikes, no);
        zeroed(&mut self.out_charge, out_width);
        zeroed(&mut self.hidden_error, width);
        zeroed(&mut self.output_error, out_width);
        zeroed(&mut self.feedback, width);
        zeroed(&mut self.sent, out_width);
        zeroed(&mut self.message, width);
        zeroed(&mut self.target, out_width)[..no].copy_from_slice(target);
        #[cfg(target_arch = "aarch64")]
        if layers.neon {
            self.spikes.resize(STEPS * width / 32, 0); // every step writes its masks
            self.hidden_charge.resize(STEPS * width, 0.0); // every element is written below
            self.hidden_predicted.resize(STEPS * width, 0.0);
            let words = groups.spikes.len().div_ceil(64);
            for start in (0..width).step_by(HIDDEN_BLOCK) {
                // Safety: the fire bits name this sample's groups, whose rows
                // are width wide; the three buffers are STEPS x width.
                unsafe {
                    neon::hidden_prepare(
                        groups.weight.as_ptr() as *const f32, groups.width, start, groups.fire, words, STEPS, width,
                        (self.hidden_charge.as_mut_ptr() as *mut f32).add(start),
                        (self.hidden_history.voltage.as_mut_ptr() as *mut f32).add(start),
                        (self.hidden_predicted.as_mut_ptr() as *mut f32).add(start),
                    );
                }
            }
        }
    }

    /// Step t's hidden layer, HIDDEN_BLOCK neurons at a time in one pass: the
    /// charge is summed in registers and used at once by both IF neurons
    /// (prediction: charge only; representation: charge plus feedback), then
    /// the error, the slope at the prediction's pre-reset voltage, the history
    /// and the spike train. Same arithmetic as if_step and the separate loops
    /// it replaces, in the same order. Padded columns never fire. With NEON
    /// only the representation's part is left here (see start), and the step
    /// keeps its spike mask instead of updating spike trains (see backward).
    #[inline(always)]
    pub(crate) fn hidden(&mut self, layers: &Layers, groups: &SampleGroups, t: usize) {
        let (width, alpha) = (layers.width, layers.alpha);
        for start in (0..width).step_by(HIDDEN_BLOCK) {
            let (block, at) = (start..start + HIDDEN_BLOCK, t * width + start..t * width + start + HIDDEN_BLOCK);
            #[cfg(target_arch = "aarch64")]
            if layers.neon {
                // Safety: every slice is HIDDEN_BLOCK long.
                let fired = unsafe {
                    neon::hidden_step(
                        alpha as f32, self.hidden_charge[at.clone()].as_ptr() as *const f32,
                        self.hidden_predicted[at.clone()].as_ptr() as *const f32,
                        self.v_rep[block.clone()].as_mut_ptr() as *mut f32, self.hidden_error[block.clone()].as_mut_ptr() as *mut f32,
                        self.feedback[block].as_ptr() as *const f32, self.hidden_history.error[at].as_mut_ptr() as *mut f32,
                    )
                };
                self.hidden_fired[start / 32] = fired;
                self.spikes[t * width / 32 + start / 32] = fired;
                continue;
            }
            let charge = groups.charge_block(t, start);
            let v_pred: &mut [Real; HIDDEN_BLOCK] = (&mut self.v_pred[block.clone()]).try_into().unwrap();
            let v_rep: &mut [Real; HIDDEN_BLOCK] = (&mut self.v_rep[block.clone()]).try_into().unwrap();
            let error: &mut [Real; HIDDEN_BLOCK] = (&mut self.hidden_error[block.clone()]).try_into().unwrap();
            let trains: &mut [u32; HIDDEN_BLOCK] = (&mut self.hidden_trains[block.clone()]).try_into().unwrap();
            let feedback: &[Real; HIDDEN_BLOCK] = self.feedback[block].try_into().unwrap();
            let slope: &mut [Real; HIDDEN_BLOCK] = (&mut self.hidden_history.slope[at.clone()]).try_into().unwrap();
            let record: &mut [Real; HIDDEN_BLOCK] = (&mut self.hidden_history.error[at]).try_into().unwrap();
            let mut fired = 0u32;
            for j in 0..HIDDEN_BLOCK {
                let u = v_pred[j] + charge[j];
                let predicted = if u >= THRESHOLD { 1.0 } else { 0.0 };
                v_pred[j] = if u >= THRESHOLD { u - THRESHOLD } else { u };
                let v = v_rep[j] + (charge[j] + feedback[j]);
                let spike = if v >= THRESHOLD { 1.0 } else { 0.0 };
                v_rep[j] = if v >= THRESHOLD { v - THRESHOLD } else { v };
                error[j] += alpha * (spike - predicted - error[j]);
                slope[j] = surrogate_slope(u);
                record[j] = error[j];
                trains[j] |= (spike as u32) << t;
                fired |= (spike as u32) << j;
            }
            self.hidden_fired[start / 32] = fired;
        }
    }

    /// Step t's output layer: the charge as weighted_sum computes it (the rows
    /// of the hidden neurons that fired, in order, then the bias),
    /// CHARGE_BLOCK columns at a time in registers; then if_step, the error
    /// toward the teacher, the slope, the history and the message sent back,
    /// error * slope. Returns the outputs whose message is nonzero, bit o for
    /// output o (no <= 64).
    #[inline(always)]
    pub(crate) fn output(&mut self, layers: &Layers, t: usize) -> u64 {
        let (nh, no, out_width, alpha, weight_1p) = (layers.nh, layers.no, layers.out_width, layers.alpha, layers.weight_1p);
        let teaching = t % TEACHER_EVERY == TEACHER_EVERY - 1;
        let mut sending = 0u64;
        #[cfg(target_arch = "aarch64")]
        if layers.neon {
            for start in (0..out_width).step_by(CHARGE_BLOCK) {
                let _ = &weight_1p[nh * out_width + start..nh * out_width + start + CHARGE_BLOCK]; // the bias row, in bounds
                let (block, at) = (start..start + CHARGE_BLOCK, t * out_width + start..t * out_width + start + CHARGE_BLOCK);
                // Safety: rows 0..=nh are out_width wide; every other slice is CHARGE_BLOCK long.
                let bits = unsafe {
                    neon::output_block(
                        weight_1p[start..].as_ptr() as *const f32, out_width, &self.hidden_fired, nh, teaching, alpha as f32,
                        self.v_out[block.clone()].as_mut_ptr() as *mut f32, self.output_error[block.clone()].as_mut_ptr() as *mut f32,
                        self.target[block.clone()].as_ptr() as *const f32,
                        self.output_history.slope[at.clone()].as_mut_ptr() as *mut f32, self.output_history.error[at].as_mut_ptr() as *mut f32,
                        self.sent[block].as_mut_ptr() as *mut f32,
                    )
                };
                if start < 64 {
                    sending |= (bits as u64) << start;
                }
            }
            return sending;
        }
        for start in (0..no).step_by(CHARGE_BLOCK) {
            let mut sum = [0.0; CHARGE_BLOCK];
            let row = |i: usize| -> &[Real; CHARGE_BLOCK] {
                weight_1p[i * out_width + start..i * out_width + start + CHARGE_BLOCK].try_into().unwrap()
            };
            for (word, &fired) in self.hidden_fired.iter().enumerate() {
                let mut fired = fired;
                while fired != 0 {
                    let i = word * 32 + fired.trailing_zeros() as usize;
                    fired &= fired - 1;
                    for (s, w) in sum.iter_mut().zip(row(i)) {
                        *s += w;
                    }
                }
            }
            for (s, b) in sum.iter_mut().zip(row(nh)) {
                *s += b;
            }
            let len = CHARGE_BLOCK.min(no - start);
            self.out_charge[start..start + len].copy_from_slice(&sum[..len]);
        }
        if_step(&mut self.v_out[..no], &self.out_charge[..no], &mut self.u_out, &mut self.output_spikes);
        let (output_slope, output_record) = self.output_history.step(t);
        let neurons = self.output_error.iter_mut().zip(&self.output_spikes).zip(&self.target[..no]).zip(&self.u_out)
            .zip(output_slope.iter_mut()).zip(output_record.iter_mut()).zip(self.sent.iter_mut());
        for (o, ((((((e, &spike), &target), &u), slope), record), sent)) in neurons.enumerate() {
            let teacher = if teaching { target } else { 0.0 };
            *e += alpha * (teacher - spike - *e);
            *slope = surrogate_slope(u);
            *record = *e;
            *sent = *e * *slope;
            sending |= ((*sent != 0.0) as u64) << (o % 64);
        }
        sending
    }

    /// The feedback for the next step only, through the current W1^T;
    /// learning treats it as given. The message W1 @ sent, one output after
    /// another along the transposed weights' rows, so each message adds its
    /// terms in output order.
    ///
    /// An output that is not taught and does not fire keeps an error of
    /// exactly zero and sends zero (all but 1.1 of the 10 per step here), so
    /// only the outputs that send are visited: adding 0 * w changes nothing
    /// but, at most, the sign of a zero message, which no later step can see
    /// unless a hidden charge is exactly zero. The sum stays in memory; kept in
    /// registers across this loop it compiled to scalar code.
    #[inline(always)]
    pub(crate) fn feedback(&mut self, layers: &Layers, sending: u64) {
        let (nh, no, width, weight_1t) = (layers.nh, layers.no, layers.width, layers.weight_1t);
        #[cfg(target_arch = "aarch64")]
        if layers.neon && no <= 64 && nh.is_multiple_of(HIDDEN_BLOCK) {
            for start in (0..nh).step_by(HIDDEN_BLOCK) {
                let block = start..start + HIDDEN_BLOCK;
                // Safety: sending only has bits below no; weight_1t is no rows of width.
                unsafe {
                    neon::feedback_block(
                        weight_1t.as_ptr() as *const f32, width, start, sending, self.sent.as_ptr() as *const f32,
                        self.hidden_error[block.clone()].as_ptr() as *const f32, self.feedback[block].as_mut_ptr() as *mut f32,
                        FEEDBACK_GAIN as f32, FEEDBACK_LEAK as f32, FEEDBACK_CLIP as f32,
                    );
                }
            }
            return;
        }
        self.message.fill(-0.0); // where a float sum starts
        if no <= 64 {
            let mut bits = sending;
            while bits != 0 {
                let o = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                add_scaled(&mut self.message, self.sent[o], &weight_1t[o * width..(o + 1) * width]);
            }
        } else {
            for (&s, weights) in self.sent.iter().zip(weight_1t.chunks_exact(width)) {
                add_scaled(&mut self.message, s, weights);
            }
        }
        for start in (0..nh).step_by(HIDDEN_BLOCK) {
            let end = nh.min(start + HIDDEN_BLOCK);
            let neurons = self.feedback[start..end].iter_mut().zip(&self.hidden_error[start..end]).zip(&self.message[start..end]);
            for ((feedback, &error), &message) in neurons {
                let f = FEEDBACK_GAIN * message - FEEDBACK_LEAK * error;
                *feedback = f.clamp(-FEEDBACK_CLIP, FEEDBACK_CLIP);
            }
        }
    }

    /// After the last step: the sample's gradients, added to layer 0's in
    /// `input_eligibility` and layer 1's in `hidden_gradient` (or, with NEON
    /// in reverse mode and 32 hidden neurons, `column_gradient`). Returns its
    /// PC energy term (0 unless `with_energy`): from the errors the history
    /// recorded at every step (padded columns hold zero), summed once per
    /// sample in eight lanes instead of a long chain of scalar additions every
    /// step. It does not feed into learning.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
    pub(crate) fn backward(&mut self, layers: &Layers, groups: &SampleGroups, reverse: bool, with_energy: bool,
                input_eligibility: &mut InputEligibility, hidden_gradient: &mut [Real], column_gradient: &mut [Real]) -> Real {
        let (nh, no, width, out_width, neon) = (layers.nh, layers.no, layers.width, layers.out_width, layers.neon);
        let energy = if with_energy {
            0.5 * (sum_squares(&self.hidden_history.error) + sum_squares(&self.output_history.error))
        } else {
            0.0
        };
        // Layer 0. With NEON in reverse mode and 32 hidden neurons, only the
        // neurons whose error left zero (neon::active_credit).
        #[cfg(target_arch = "aarch64")]
        let done = neon && reverse && width == HIDDEN_BLOCK && input_eligibility.run_active(groups, &mut self.hidden_history);
        #[cfg(not(target_arch = "aarch64"))]
        let done = false;
        if !done {
            #[cfg(target_arch = "aarch64")]
            if neon {
                self.hidden_history.fill_slopes();
            }
            if reverse {
                self.hidden_history.reverse::<HIDDEN_BLOCK>(neon);
            }
            input_eligibility.run(groups, &self.hidden_history, reverse, neon);
        }
        if reverse {
            self.output_history.reverse::<CHARGE_BLOCK>(neon);
        }
        // Layer 1. With NEON in reverse mode and 32 hidden neurons, by output
        // column from the step masks, for the outputs whose error left zero.
        #[cfg(target_arch = "aarch64")]
        if neon && reverse && width == HIDDEN_BLOCK {
            let errors = &self.output_history.error;
            let outputs = (0..no).filter(|&o| errors.chunks_exact(out_width).any(|row| row[o] != 0.0)).fold(0u32, |m, o| m | 1 << o);
            // Safety: the influence is STEPS x out_width; column_gradient has
            // a COLUMN for each of the out_width outputs.
            unsafe {
                neon::output_columns(
                    &self.spikes, self.output_history.influence.as_ptr() as *const f32, out_width, outputs,
                    column_gradient.as_mut_ptr() as *mut f32, COLUMN,
                );
            }
            return energy;
        }
        // The other NEON paths read the spike trains, built from the masks.
        #[cfg(target_arch = "aarch64")]
        if neon {
            let words = width / 32;
            for (j, train) in self.hidden_trains.iter_mut().enumerate() {
                *train = (0..STEPS).fold(0, |train, t| train | (self.spikes[t * words + j / 32] >> (j % 32) & 1) << t);
            }
        }
        let trains = self.hidden_trains[..nh].iter().chain(std::iter::once(&u32::MAX)); // the bias input is always 1
        for (row, &spikes) in hidden_gradient.chunks_exact_mut(no).zip(trains) {
            if reverse {
                row_influence::<OUTPUT_BLOCK, true>(spikes, &self.output_history, row);
            } else {
                row_eligibility::<OUTPUT_BLOCK, true>(spikes, &self.output_history, row);
            }
        }
        energy
    }
}
