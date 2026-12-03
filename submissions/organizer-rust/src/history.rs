//! A sample's recorded slopes and errors, the reverse pass over them, and
//! the gradient rows (layer 0 by input group).

use crate::*;

/// Columns handled together by row_eligibility; their state fits in
/// registers. Layer 0 has 32 columns, layer 1 the contest's 10, so neither
/// computes padding; other sizes are padded with zero columns.
pub(crate) const HIDDEN_BLOCK: usize = 32;
pub(crate) const OUTPUT_BLOCK: usize = 10;

/// Columns of the output layer handled together: three 4-wide vectors, the
/// contest's 10 outputs plus 2 zero columns. The output state and history
/// are padded to a multiple of it, so the NEON steps store whole vectors.
pub(crate) const CHARGE_BLOCK: usize = 12;
const _: () = assert!(HIDDEN_BLOCK == 32, "the hidden spike masks are one u32 per block");

/// One sample's postsynaptic slopes and errors at every step, STEPS x width,
/// width padded to a multiple of a block (HIDDEN_BLOCK for layer 0,
/// CHARGE_BLOCK for layer 1). Padded columns have zero error; with NEON the
/// output's padded slopes hold surrogate_slope(0), which multiplies zeros.
/// With NEON the hidden layer records its pre-reset voltages instead of the
/// slopes (see neon::hidden_prepare).
#[derive(Default)]
pub(crate) struct History {
    n: usize,
    width: usize,
    pub(crate) slope: Vec<Real>,
    pub(crate) error: Vec<Real>,
    pub(crate) voltage: Vec<Real>,   // the hidden layer with NEON: pre-reset voltages, STEPS x width
    pub(crate) influence: Vec<Real>, // reverse mode only: STEPS x width, see reverse()
}

impl History {
    /// Every element is written during the sample when the layer fills its
    /// width (the contest's 32 hidden neurons) or when the caller writes the
    /// padding too (`padding_written`), so then the buffers are only resized,
    /// not zeroed; other padded layers are zeroed.
    pub(crate) fn start(&mut self, n: usize, block: usize, padding_written: bool) {
        self.n = n;
        self.width = n.div_ceil(block) * block;
        for buffer in [&mut self.slope, &mut self.error] {
            if n < self.width && !padding_written {
                zeroed(buffer, STEPS * self.width);
            } else {
                buffer.resize(STEPS * self.width, 0.0);
            }
        }
        self.voltage.resize(STEPS * self.width, 0.0); // written in whole blocks when used
    }

    /// The slopes at the recorded pre-reset voltages, for the paths that need
    /// all of them (NEON in causal mode or with another hidden width).
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn fill_slopes(&mut self) {
        for (slope, &u) in self.slope.iter_mut().zip(&self.voltage) {
            *slope = surrogate_slope(u);
        }
    }

    /// Step t's slope and error rows.
    pub(crate) fn step(&mut self, t: usize) -> (&mut [Real], &mut [Real]) {
        let row = t * self.width..t * self.width + self.n;
        (&mut self.slope[row.clone()], &mut self.error[row])
    }

    /// Reverse mode, the default on the CPU (PCSNN_ELIGIBILITY=causal turns it off).
    ///
    /// A synapse's voltage and trace are linear in its input spikes, so a
    /// row's sum_t error_t * trace_t is the sum, over the steps s where the
    /// input fires, of influence(s): what one spike at step s adds to that
    /// sum. influence comes from one pass backward from step 31, the adjoint
    /// of synapse_step, once per sample and column instead of once per row:
    ///
    ///     later(t)     = error(t) + (1 - alpha) * later(t + 1)
    ///     influence(t) = alpha * slope(t) * later(t) + (1 - slope(t)) * influence(t + 1)
    ///
    /// Same gradient to rounding, but step t now depends on later steps'
    /// errors, which a neuron running online could not know. The contest's
    /// rules allow it: the gradient is defined as the sum over the run.
    ///
    /// BLOCK columns at a time (width is a multiple of it), with later and
    /// the last influence in registers from step 31 down to step 0, as in
    /// row_eligibility. Every column is written, the zero padding included.
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
    pub(crate) fn reverse<const BLOCK: usize>(&mut self, neon: bool) {
        let (width, alpha) = (self.width, alpha());
        self.influence.resize(STEPS * width, 0.0); // every element is overwritten below
        #[cfg(target_arch = "aarch64")]
        if neon && (BLOCK == 32 || BLOCK == 12) {
            let (slope, error, influence) = (self.slope.as_ptr() as *const f32, self.error.as_ptr() as *const f32, self.influence.as_mut_ptr() as *mut f32);
            for start in (0..width).step_by(BLOCK) {
                // Safety: all three arrays are STEPS x width and start + BLOCK <= width.
                unsafe {
                    if BLOCK == 32 {
                        neon::reverse::<8>(slope, error, influence, width, start, STEPS, alpha as f32);
                    } else {
                        neon::reverse::<3>(slope, error, influence, width, start, STEPS, alpha as f32);
                    }
                }
            }
            return;
        }
        for start in (0..width).step_by(BLOCK) {
            let (mut later, mut next) = ([0.0; BLOCK], [0.0; BLOCK]);
            for t in (0..STEPS).rev() {
                let at = t * width + start;
                let slope: &[Real; BLOCK] = self.slope[at..at + BLOCK].try_into().unwrap();
                let error: &[Real; BLOCK] = self.error[at..at + BLOCK].try_into().unwrap();
                let now: &mut [Real; BLOCK] = (&mut self.influence[at..at + BLOCK]).try_into().unwrap();
                for j in 0..BLOCK {
                    later[j] = fma(1.0 - alpha, later[j], error[j]);
                    next[j] = fma(alpha * slope[j], later[j], (1.0 - THRESHOLD * slope[j]) * next[j]);
                    now[j] = next[j];
                }
            }
        }
    }
}

/// Reverse mode's row_eligibility: add (or subtract) influence at each of the
/// row's spike times into acc, which is at most history.width long. Needs
/// History::reverse() first. BLOCK columns at a time, their sums in registers
/// across all the row's spikes; same additions in the same order. A full
/// block is loaded as one array: copying a shorter, runtime-length part made
/// the compiler keep the 32 sums in scalar registers, 32 scalar adds a spike.
pub(crate) fn row_influence<const BLOCK: usize, const SUBTRACT: bool>(spikes: u32, history: &History, acc: &mut [Real]) {
    if spikes == 0 {
        return;
    }
    for start in (0..acc.len()).step_by(BLOCK) {
        let len = BLOCK.min(acc.len() - start);
        if len == BLOCK {
            let block: &mut [Real; BLOCK] = (&mut acc[start..start + BLOCK]).try_into().unwrap();
            let mut sum = *block;
            add_influence::<BLOCK, SUBTRACT>(spikes, history, start, &mut sum);
            *block = sum;
        } else {
            let mut sum = [0.0; BLOCK];
            sum[..len].copy_from_slice(&acc[start..]);
            add_influence::<BLOCK, SUBTRACT>(spikes, history, start, &mut sum);
            acc[start..].copy_from_slice(&sum[..len]);
        }
    }
}

#[inline(always)]
fn add_influence<const BLOCK: usize, const SUBTRACT: bool>(spikes: u32, history: &History, start: usize, sum: &mut [Real; BLOCK]) {
    let mut bits = spikes;
    while bits != 0 {
        let t = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let at = t * history.width + start;
        let influence: &[Real; BLOCK] = history.influence[at..at + BLOCK].try_into().unwrap();
        for j in 0..BLOCK {
            if SUBTRACT {
                sum[j] -= influence[j];
            } else {
                sum[j] += influence[j];
            }
        }
    }
}

/// One row of synapses (one input, with spike train `spikes`, bit t for step
/// t) through the sample's 32 steps, adding sum_t error * trace into acc, or
/// subtracting it when SUBTRACT. The forward pass never reads eligibility, so
/// it runs first and records the history; then time can be the inner loop
/// here, and a block of the row's voltages, traces and sums stays in
/// registers instead of going to memory every step. Each step still uses
/// only that step's values, in the same order as a step-by-step update.
///
/// Before the input's first spike everything is zero, so the row starts there.
pub(crate) fn row_eligibility<const BLOCK: usize, const SUBTRACT: bool>(spikes: u32, history: &History, acc: &mut [Real]) {
    if spikes == 0 {
        return;
    }
    let (width, alpha) = (history.width, alpha());
    let first = spikes.trailing_zeros() as usize;
    for start in (0..history.n).step_by(BLOCK) {
        let len = BLOCK.min(history.n - start);
        let (mut voltage, mut trace, mut sum) = ([0.0; BLOCK], [0.0; BLOCK], [0.0; BLOCK]);
        sum[..len].copy_from_slice(&acc[start..start + len]);
        for t in first..STEPS {
            let a = (spikes >> t & 1) as Real;
            let at = t * width + start;
            let slope: &[Real; BLOCK] = history.slope[at..at + BLOCK].try_into().unwrap();
            let error: &[Real; BLOCK] = history.error[at..at + BLOCK].try_into().unwrap();
            for j in 0..BLOCK {
                synapse_step(&mut voltage[j], &mut trace[j], a, slope[j], alpha);
                if SUBTRACT {
                    sum[j] -= error[j] * trace[j];
                } else {
                    sum[j] += error[j] * trace[j];
                }
            }
        }
        acc[start..start + len].copy_from_slice(&sum[..len]);
    }
}

/// Layer 0's eligibility for one sample, one row per input group: the inputs
/// of a group have identical rows, and an input that never fires has a zero
/// row.
///
/// Each row sums error * trace over the steps, and finish() adds those sums
/// into the gradient rows of the group's inputs once per sample instead of
/// every step. Same terms, added in a different order, so the gradient
/// matches the full Eligibility to rounding (see the test at the bottom).
#[derive(Default)]
pub(crate) struct InputEligibility {
    n_out: usize,
    credit: Vec<Real>,   // sum of error * trace over the sample, per group
    pub(crate) gradient: Vec<Real>, // -sum of the credits over the batch, (n_in + 1) x n_out
}

impl InputEligibility {
    /// Zero gradient for a new batch.
    pub(crate) fn reset(&mut self, n_in: usize, n_out: usize) {
        self.n_out = n_out;
        zeroed(&mut self.gradient, (n_in + 1) * n_out);
    }

    /// The whole sample, from its groups and its hidden slopes and errors;
    /// `reverse` picks the non-causal reverse mode (history already reversed).
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
    pub(crate) fn run(&mut self, groups: &SampleGroups, history: &History, reverse: bool, neon: bool) {
        let width = history.width; // credit rows padded like the history, so row_influence runs whole blocks
        let credit = zeroed(&mut self.credit, groups.spikes.len() * width);
        #[cfg(target_arch = "aarch64")]
        if neon && reverse && width.is_multiple_of(HIDDEN_BLOCK) && history.influence.len() >= STEPS * width {
            for (credit, &spikes) in credit.chunks_exact_mut(width).zip(groups.spikes) {
                for start in (0..width).step_by(HIDDEN_BLOCK) {
                    // Safety: influence is STEPS x width, credit rows width long.
                    unsafe {
                        neon::influence_rows::<8, false>(
                            spikes, (history.influence.as_ptr() as *const f32).add(start), width, (credit.as_mut_ptr() as *mut f32).add(start),
                        );
                    }
                }
            }
            self.finish(groups, width);
            return;
        }
        for (credit, &spikes) in credit.chunks_exact_mut(width).zip(groups.spikes) {
            if reverse {
                row_influence::<HIDDEN_BLOCK, false>(spikes, history, credit);
            } else {
                row_eligibility::<HIDDEN_BLOCK, false>(spikes, history, credit);
            }
        }
        self.finish(groups, width);
    }

    /// Reverse mode with NEON and 32 hidden columns: the credit of the active
    /// columns only (neon::active_credit), then the gradient rows as in run;
    /// with no active column the credit is zero and the rows stay as they are.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn run_active(&mut self, groups: &SampleGroups, history: &mut History) -> bool {
        let width = history.width;
        history.influence.resize(STEPS * width, 0.0); // scratch
        self.credit.resize(groups.spikes.len() * width, 0.0); // every row is written when any column is active
        // Safety: voltage and error are STEPS x 32, influence has room for
        // STEPS x 32, credit has a row of 32 per group.
        let active = unsafe {
            neon::active_credit(
                history.voltage.as_ptr() as *const f32, history.error.as_ptr() as *const f32, STEPS, alpha() as f32,
                groups.spikes, history.influence.as_mut_ptr() as *mut f32, self.credit.as_mut_ptr() as *mut f32,
            )
        };
        if active {
            self.finish(groups, width);
        }
        true
    }

    /// After the sample's last step: each input's gradient row gets its group's credit.
    fn finish(&mut self, groups: &SampleGroups, width: usize) {
        let n_out = self.n_out;
        for &(i, group) in groups.members {
            let credit = &self.credit[group * width..group * width + n_out];
            for (gradient, credit) in self.gradient[i * n_out..(i + 1) * n_out].iter_mut().zip(credit) {
                *gradient -= credit;
            }
        }
    }
}
