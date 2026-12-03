//! The neurons and synapses one step at a time: the IF step, the surrogate
//! slope, a synapse's voltage and trace, the step-by-step eligibility the
//! check case uses, and small vector sums.

use crate::*;

/// a * b + c, as one fused multiply-add where the CPU has it (always on
/// aarch64, so on the Orin's NEON): one instruction and one rounding instead
/// of two. Elsewhere a plain multiply and add, since mul_add without hardware
/// FMA is a slow library call. Results differ in rounding between the two.
#[inline(always)]
pub(crate) fn fma(a: Real, b: Real, c: Real) -> Real {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Stand-in for d(spike)/d(voltage) at the pre-reset voltage u.
pub(crate) fn surrogate_slope(u: Real) -> Real {
    let d = 1.0 + (u - THRESHOLD).abs() / 0.5;
    0.5 / (d * d)
}

/// Non-leaky IF neurons with soft reset: add charge, fire where the voltage
/// reaches the threshold, subtract it. Writes the pre-reset voltage into u
/// and the spikes into spikes.
pub(crate) fn if_step(voltage: &mut [Real], charge: &[Real], u: &mut [Real], spikes: &mut [Real]) {
    let neurons = voltage.iter_mut().zip(charge).zip(u.iter_mut()).zip(spikes.iter_mut());
    for (((voltage, &charge), u), spike) in neurons {
        let v = *voltage + charge;
        *u = v;
        let fired = v >= THRESHOLD;
        *spike = if fired { 1.0 } else { 0.0 };
        *voltage = if fired { v - THRESHOLD } else { v };
    }
}

/// One synapse's eligibility for one step: input spike a, surrogate slope of
/// the postsynaptic neuron. Every eligibility in this file goes through here.
#[inline(always)]
pub(crate) fn synapse_step(voltage: &mut Real, trace: &mut Real, a: Real, slope: Real, alpha: Real) {
    let v = *voltage + a; // this step's charge adds the input spike
    let spike = v * slope; // chain rule through the surrogate
    *voltage = v - THRESHOLD * spike; // a spike subtracts the threshold
    *trace += alpha * (spike - *trace); // same low-pass as the error
}

/// out (n x n_out) = spikes (n x n_in) @ weight + bias. Spikes are 0 or 1, so
/// the product just adds the rows of the neurons that fired. The spikes of
/// 32 inputs at a time become the bits of a mask first, and only the set
/// bits are visited, in order: one hard-to-predict branch per input was
/// slower than a branch-free mask and a loop over the inputs that fired.
pub(crate) fn weighted_sum(spikes: &[Real], weight: &[Real], bias: &[Real], out: &mut [Real], n_in: usize) {
    let n_out = bias.len();
    for (row_spikes, row_out) in spikes.chunks(n_in).zip(out.chunks_mut(n_out)) {
        row_out.fill(0.0);
        for (word, spikes) in row_spikes.chunks(32).enumerate() {
            let mut fired = 0u32;
            for (bit, &s) in spikes.iter().enumerate() {
                fired |= ((s != 0.0) as u32) << bit;
            }
            while fired != 0 {
                let i = word * 32 + fired.trailing_zeros() as usize;
                fired &= fired - 1;
                for (o, w) in row_out.iter_mut().zip(&weight[i * n_out..(i + 1) * n_out]) {
                    *o += w;
                }
            }
        }
        for (o, b) in row_out.iter_mut().zip(bias) {
            *o += b;
        }
    }
}

/// How each weight of one layer moves that layer's predicted-spike trace.
/// The bias counts as one more input that is always 1, so a synapse array is
/// n x (n_in + 1) x n_out and the gradient (n_in + 1) x n_out; the last row
/// belongs to the bias.
#[derive(Default)]
pub(crate) struct Eligibility {
    n_in: usize,
    n_out: usize,
    voltage: Vec<Real>,  // d(voltage)/d(weight), carried over steps
    pub(crate) trace: Vec<Real>,    // d(predicted trace)/d(weight)
    pub(crate) gradient: Vec<Real>, // running sum of -error * trace
}

impl Eligibility {
    pub(crate) fn new(n: usize, n_in: usize, n_out: usize) -> Self {
        let mut eligibility = Eligibility::default();
        eligibility.reset(n, n_in, n_out);
        eligibility
    }

    /// Back to zero for a batch of n samples, reusing the buffers.
    fn reset(&mut self, n: usize, n_in: usize, n_out: usize) {
        (self.n_in, self.n_out) = (n_in, n_out);
        zeroed(&mut self.voltage, n * (n_in + 1) * n_out);
        zeroed(&mut self.trace, n * (n_in + 1) * n_out);
        zeroed(&mut self.gradient, (n_in + 1) * n_out);
    }

    /// One step for every synapse: pre is n x n_in, slope and error are n x n_out.
    /// Iterators instead of indexing, so the inner loop has no bounds checks
    /// and compiles to SIMD.
    pub(crate) fn update(&mut self, pre: &[Real], slope: &[Real], error: &[Real]) {
        let (n_in, n_out, alpha) = (self.n_in, self.n_out, alpha());
        let size = (n_in + 1) * n_out;
        let samples = self.voltage.chunks_exact_mut(size).zip(self.trace.chunks_exact_mut(size));
        for (k, (voltage, trace)) in samples.enumerate() {
            let slope = &slope[k * n_out..(k + 1) * n_out];
            let error = &error[k * n_out..(k + 1) * n_out];
            let pre = pre[k * n_in..(k + 1) * n_in].iter().chain(std::iter::once(&1.0)); // the bias input is always 1
            let rows = voltage.chunks_exact_mut(n_out).zip(trace.chunks_exact_mut(n_out));
            for (((voltage, trace), gradient), &a) in rows.zip(self.gradient.chunks_exact_mut(n_out)).zip(pre) {
                let synapses = voltage.iter_mut().zip(trace.iter_mut()).zip(gradient.iter_mut());
                for (((voltage, trace), gradient), (&slope, &error)) in synapses.zip(slope.iter().zip(error)) {
                    synapse_step(voltage, trace, a, slope, alpha);
                    *gradient -= error * *trace;
                }
            }
        }
    }
}

/// sum += s * weights, element by element, each as one fused multiply-add.
pub(crate) fn add_scaled(sum: &mut [Real], s: Real, weights: &[Real]) {
    for (m, w) in sum.iter_mut().zip(weights) {
        *m = fma(s, *w, *m);
    }
}

/// The sum of the squares of values, in eight interleaved partial sums.
pub(crate) fn sum_squares(values: &[Real]) -> Real {
    let mut lanes = [0.0; 8];
    let chunks = values.chunks_exact(8);
    let mut total: Real = chunks.remainder().iter().map(|v| v * v).sum();
    for chunk in chunks {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane = fma(v, v, *lane);
        }
    }
    for lane in lanes {
        total += lane;
    }
    total
}
