//! Hand-written NEON (aarch64) versions of the per-step loops of
//! loss_and_gradients, for the Orin. The compiler's autovectorized code for
//! these loops changed with unrelated edits (accumulators kept in 32 scalar
//! registers, scalar multiply-adds), so the hot steps are spelled out here.
//! Each function does the same float operations, in the same order, as the
//! portable code it replaces (sample.rs, history.rs), so results are bitwise identical
//! (tested by `neon_matches_portable`); PCSNN_NEON=0 turns them off.
//! Only for Real = f32: 4 lanes per 128-bit register.

// The kernels index their arrays of registers by vector (k, p, v), unrolled;
// iterator chains would hide that.
#![allow(clippy::needless_range_loop)]

use std::arch::aarch64::*;

/// The prediction half of 32 hidden neurons (one HIDDEN_BLOCK) for every
/// step of a sample at once, from zero voltage: at step t the charge, the
/// sum of the weight rows (`width` apart, from column `start`) of the groups
/// whose bits are set in fire[t * words..][..words], in order, from zero;
/// then the prediction IF, which sees no feedback, so no step waits for the
/// rest of the layer and the voltage stays in registers. Records each step's
/// charge, pre-reset voltage u (the backward pass computes the slopes it
/// needs from it) and prediction (0.0 or 1.0), rows `stride` apart.
///
/// Safety: every set bit g must have a row: weight[g * width + start..][..32]
/// in bounds; fire has steps * words words; charge, voltage and predicted
/// cover steps rows of 32 values, `stride` apart.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn hidden_prepare(
    weight: *const f32, width: usize, start: usize, fire: &[u64], words: usize, steps: usize, stride: usize,
    charge: *mut f32, voltage: *mut f32, predicted: *mut f32,
) {
    let one = vdupq_n_f32(1.0); // THRESHOLD
    let one_bits = vreinterpretq_u32_f32(one);
    let mut v_pred = [vdupq_n_f32(0.0); 8];
    for t in 0..steps {
        let mut c = [vdupq_n_f32(0.0); 8];
        for (word, &bits) in fire[t * words..(t + 1) * words].iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let g = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let row = weight.add(g * width + start);
                for k in 0..8 {
                    c[k] = vaddq_f32(c[k], vld1q_f32(row.add(4 * k)));
                }
            }
        }
        let at = t * stride;
        for k in 0..8 {
            let u = vaddq_f32(v_pred[k], c[k]);
            let fired = vcgeq_f32(u, one);
            v_pred[k] = vbslq_f32(fired, vsubq_f32(u, one), u);
            vst1q_f32(charge.add(at + 4 * k), c[k]);
            vst1q_f32(voltage.add(at + 4 * k), u);
            vst1q_f32(predicted.add(at + 4 * k), vreinterpretq_f32_u32(vandq_u32(fired, one_bits)));
        }
    }
}

/// The rest of a step of 32 hidden neurons, after hidden_prepare: the
/// representation IF (the step's charge plus feedback), the error toward
/// the prediction and its record, as in sample.rs. Returns the bits of the
/// neurons that fired (the caller keeps them per step; no per-neuron spike
/// trains are kept).
///
/// Safety: every pointer covers 32 values.
#[inline(always)]
pub unsafe fn hidden_step(
    alpha: f32, charge: *const f32, predicted: *const f32, v_rep: *mut f32, error: *mut f32, feedback: *const f32, record: *mut f32,
) -> u32 {
    let one = vdupq_n_f32(1.0); // THRESHOLD
    let one_bits = vreinterpretq_u32_f32(one);
    let alpha = vdupq_n_f32(alpha);
    let lane_bit: uint32x4_t = vld1q_u32([1u32, 2, 4, 8].as_ptr());
    let mut fired = 0u32;
    for k in 0..8 {
        let at = 4 * k;
        // Representation: charge plus feedback.
        let v = vaddq_f32(vld1q_f32(v_rep.add(at)), vaddq_f32(vld1q_f32(charge.add(at)), vld1q_f32(feedback.add(at))));
        let spike_mask = vcgeq_f32(v, one);
        let spike = vreinterpretq_f32_u32(vandq_u32(spike_mask, one_bits));
        vst1q_f32(v_rep.add(at), vbslq_f32(spike_mask, vsubq_f32(v, one), v));
        // error += alpha * (spike - predicted - error)
        let e = vld1q_f32(error.add(at));
        let e = vaddq_f32(e, vmulq_f32(alpha, vsubq_f32(vsubq_f32(spike, vld1q_f32(predicted.add(at))), e)));
        vst1q_f32(error.add(at), e);
        vst1q_f32(record.add(at), e);
        fired |= vaddvq_u32(vandq_u32(spike_mask, lane_bit)) << at;
    }
    fired
}

/// Lane l is 1.0 where bit l of the index is set: four spike bits as a vector.
static NIBBLE: [[f32; 4]; 16] = {
    let mut table = [[0.0; 4]; 16];
    let mut i = 0;
    while i < 16 {
        let mut l = 0;
        while l < 4 {
            table[i][l] = ((i >> l) & 1) as f32;
            l += 1;
        }
        i += 1;
    }
    table
};

/// Layer 1's gradient for one sample in reverse mode, by output column (as
/// pan-jia-cheng's entry does it): for each output o set in `outputs`,
/// column o of `gradient` (32 hidden rows, then the bias at 32; columns
/// `column` apart) gets the influence of every step (`influence`, rows
/// `stride` apart) subtracted where the hidden neuron fired at that step
/// (`spikes`, one mask per step) and at every step for the bias, in step
/// order. These are influence_rows' subtractions in the same order:
/// subtracting 0 * influence where a neuron did not fire changes nothing (a
/// gradient is never -0), and the fused multiply-subtract by an exact 1.0
/// rounds once, as the plain subtraction did. All 32 rows at once, with loads
/// that do not wait on each other, where influence_rows went row by row
/// through the spike bits. Outputs whose error stayed +0 have zero influence
/// and are left out.
///
/// Safety: influence covers spikes.len() rows of `stride` past every set
/// output; gradient covers column * (highest output + 1) values, column >= 33.
pub unsafe fn output_columns(spikes: &[u32], influence: *const f32, stride: usize, outputs: u32, gradient: *mut f32, column: usize) {
    let mut bits = outputs;
    while bits != 0 {
        let o = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let col = gradient.add(o * column);
        let mut acc = [vdupq_n_f32(0.0); 8];
        for v in 0..8 {
            acc[v] = vld1q_f32(col.add(4 * v));
        }
        let mut bias = *col.add(32);
        for (t, &mask) in spikes.iter().enumerate() {
            let value = *influence.add(t * stride + o);
            let b = vdupq_n_f32(value);
            for v in 0..8 {
                acc[v] = vfmsq_f32(acc[v], vld1q_f32(NIBBLE[(mask >> (4 * v)) as usize & 15].as_ptr()), b);
            }
            bias -= value;
        }
        for v in 0..8 {
            vst1q_f32(col.add(4 * v), acc[v]);
        }
        *col.add(32) = bias;
    }
}

/// The layer-0 backward pass of one sample in reverse mode, for 32 hidden
/// neurons (`voltage` and `error` are steps x 32: the pre-reset voltages
/// hidden_prepare recorded, and the errors), on the active neurons only: those
/// whose error is nonzero at some step. Every other neuron's error is +0 at
/// every step (it starts at +0 and changes only when its two IF neurons
/// disagree), so its influence and its credit are exactly +0, which changes
/// no gradient. The active columns are gathered four to a vector (11.9 of 32
/// on average in the contest's run: 3 vectors instead of 8), their surrogate
/// slopes are computed here, and for each column the slope, History::reverse
/// and influence_rows do the same operations in the same order as before.
/// Writes the credit of every group (its influence summed over the steps
/// where it fires, from zero), zero in the inactive columns, and returns
/// false without writing anything when no neuron is active.
///
/// Safety: voltage and error cover steps x 32 values, influence has room for
/// steps x 32, credit for spikes.len() rows of 32.
pub unsafe fn active_credit(
    voltage: *const f32, error: *const f32, steps: usize, alpha: f32, spikes: &[u32], influence: *mut f32, credit: *mut f32,
) -> bool {
    // The active neurons: any error bit set at any step (an error is never -0).
    let mut any = [vdupq_n_u32(0); 8];
    for t in 0..steps {
        for k in 0..8 {
            any[k] = vorrq_u32(any[k], vld1q_u32(error.add(32 * t + 4 * k) as *const u32));
        }
    }
    let lane_bit: uint32x4_t = vld1q_u32([1u32, 2, 4, 8].as_ptr());
    let mut active = 0u32;
    for k in 0..8 {
        active |= vaddvq_u32(vandq_u32(vtstq_u32(any[k], any[k]), lane_bit)) << (4 * k);
    }
    if active == 0 {
        return false;
    }
    // The active columns in order; padding lanes repeat the first one (their
    // sums are never read).
    let count = active.count_ones() as usize;
    let mut columns = [active.trailing_zeros() as usize; 32];
    let mut bits = active;
    for column in columns.iter_mut().take(count) {
        *column = bits.trailing_zeros() as usize;
        bits &= bits - 1;
    }
    match count.div_ceil(4) {
        1 => active_packed::<1>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        2 => active_packed::<2>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        3 => active_packed::<3>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        4 => active_packed::<4>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        5 => active_packed::<5>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        6 => active_packed::<6>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        7 => active_packed::<7>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
        _ => active_packed::<8>(voltage, error, steps, alpha, spikes, influence, credit, &columns, count),
    }
    true
}

/// Four values of a row, at the given columns, as one vector.
#[inline(always)]
unsafe fn gather(row: *const f32, columns: &[usize]) -> float32x4_t {
    let v = vld1q_dup_f32(row.add(columns[0]));
    let v = vld1q_lane_f32::<1>(row.add(columns[1]), v);
    let v = vld1q_lane_f32::<2>(row.add(columns[2]), v);
    vld1q_lane_f32::<3>(row.add(columns[3]), v)
}

/// active_credit for V packed vectors.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn active_packed<const V: usize>(
    voltage: *const f32, error: *const f32, steps: usize, alpha: f32, spikes: &[u32], influence: *mut f32, credit: *mut f32,
    columns: &[usize; 32], count: usize,
) {
    let (keep, alpha, one, two, half) = (vdupq_n_f32(1.0 - alpha), vdupq_n_f32(alpha), vdupq_n_f32(1.0), vdupq_n_f32(2.0), vdupq_n_f32(0.5));
    // History::reverse on the packed columns, from step steps - 1 down to 0.
    let (mut later, mut next) = ([vdupq_n_f32(0.0); V], [vdupq_n_f32(0.0); V]);
    for t in (0..steps).rev() {
        for p in 0..V {
            let lanes = &columns[4 * p..4 * p + 4];
            let u = gather(voltage.add(32 * t), lanes);
            let e = gather(error.add(32 * t), lanes);
            // surrogate_slope(u) = 0.5 / (d * d), d = 1 + |u - 1| / 0.5 (/ 0.5 is * 2, exactly)
            let d = vaddq_f32(one, vmulq_f32(vabsq_f32(vsubq_f32(u, one)), two));
            let s = vdivq_f32(half, vmulq_f32(d, d));
            later[p] = vfmaq_f32(e, later[p], keep);
            next[p] = vfmaq_f32(vmulq_f32(vsubq_f32(one, s), next[p]), vmulq_f32(alpha, s), later[p]);
            vst1q_f32(influence.add(4 * V * t + 4 * p), next[p]);
        }
    }
    // Each group's credit: influence_rows from zero on the packed columns,
    // then spread to its row of 32, zero in the inactive columns.
    let zero = vdupq_n_f32(0.0);
    let mut packed = [0.0f32; 32];
    for (row, &bits) in spikes.iter().enumerate() {
        let mut sum = [zero; V];
        let mut bits = bits;
        while bits != 0 {
            let step = influence.add(4 * V * bits.trailing_zeros() as usize);
            bits &= bits - 1;
            for p in 0..V {
                sum[p] = vaddq_f32(sum[p], vld1q_f32(step.add(4 * p)));
            }
        }
        for p in 0..V {
            vst1q_f32(packed.as_mut_ptr().add(4 * p), sum[p]);
        }
        let out = credit.add(32 * row);
        for k in 0..8 {
            vst1q_f32(out.add(4 * k), zero);
        }
        for (k, &column) in columns.iter().enumerate().take(count) {
            *out.add(column) = packed[k];
        }
    }
}

/// One step of 12 output neurons (one CHARGE_BLOCK): the charge, the rows
/// (`stride` apart) of the hidden neurons set in `fired`, in order, from zero,
/// then the bias row `bias`; then if_step, the error toward the teacher (`target` when
/// `teaching`), the slope, the history and the message sent = error * slope,
/// as in sample.rs. Returns the bits of the neurons whose message is nonzero.
///
/// Safety: rows i * stride..+12 for every set bit and for `bias` in bounds;
/// every other pointer covers 12 values.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn output_block(
    weight: *const f32, stride: usize, fired: &[u32], bias: usize, teaching: bool, alpha: f32,
    v_out: *mut f32, error: *mut f32, target: *const f32, slope: *mut f32, record: *mut f32, sent: *mut f32,
) -> u32 {
    let mut c = [vdupq_n_f32(0.0); 3];
    for (word, &bits) in fired.iter().enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let i = word * 32 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let row = weight.add(i * stride);
            for k in 0..3 {
                c[k] = vaddq_f32(c[k], vld1q_f32(row.add(4 * k)));
            }
        }
    }
    let row = weight.add(bias * stride);
    let one = vdupq_n_f32(1.0); // THRESHOLD
    let one_bits = vreinterpretq_u32_f32(one);
    let (two, half, alpha) = (vdupq_n_f32(2.0), vdupq_n_f32(0.5), vdupq_n_f32(alpha));
    let lane_bit: uint32x4_t = vld1q_u32([1u32, 2, 4, 8].as_ptr());
    let mut sending = 0u32;
    for k in 0..3 {
        let at = 4 * k;
        let charge = vaddq_f32(c[k], vld1q_f32(row.add(at)));
        let u = vaddq_f32(vld1q_f32(v_out.add(at)), charge);
        let fire = vcgeq_f32(u, one);
        let spike = vreinterpretq_f32_u32(vandq_u32(fire, one_bits));
        vst1q_f32(v_out.add(at), vbslq_f32(fire, vsubq_f32(u, one), u));
        let teacher = if teaching { vld1q_f32(target.add(at)) } else { vdupq_n_f32(0.0) };
        let e = vld1q_f32(error.add(at));
        let e = vaddq_f32(e, vmulq_f32(alpha, vsubq_f32(vsubq_f32(teacher, spike), e)));
        vst1q_f32(error.add(at), e);
        vst1q_f32(record.add(at), e);
        let d = vaddq_f32(one, vmulq_f32(vabsq_f32(vsubq_f32(u, one)), two));
        let sl = vdivq_f32(half, vmulq_f32(d, d));
        vst1q_f32(slope.add(at), sl);
        let message = vmulq_f32(e, sl);
        vst1q_f32(sent.add(at), message);
        let zero = vceqzq_f32(message);
        sending |= vaddvq_u32(vbicq_u32(lane_bit, zero)) << at;
    }
    sending
}

/// The feedback of 32 hidden neurons: message = sum over the outputs set in
/// `sending`, in order, of sent[o] * (row o of W1^T, `width` apart, from
/// column `start`), each a fused multiply-add from -0.0; then
/// clamp(gain * message - leak * error, -clip, clip).
///
/// Safety: the rows of the set bits in bounds; sent covers every set bit;
/// error and feedback cover 32 values.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn feedback_block(
    weight_t: *const f32, width: usize, start: usize, sending: u64, sent: *const f32,
    error: *const f32, feedback: *mut f32, gain: f32, leak: f32, clip: f32,
) {
    let mut m = [vdupq_n_f32(-0.0); 8];
    let mut bits = sending;
    while bits != 0 {
        let o = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let s = vdupq_n_f32(*sent.add(o));
        let row = weight_t.add(o * width + start);
        for k in 0..8 {
            m[k] = vfmaq_f32(m[k], vld1q_f32(row.add(4 * k)), s); // m + w * s, one rounding, as fma(s, w, m)
        }
    }
    let (gain, leak) = (vdupq_n_f32(gain), vdupq_n_f32(leak));
    let (low, high) = (vdupq_n_f32(-clip), vdupq_n_f32(clip));
    for k in 0..8 {
        let f = vsubq_f32(vmulq_f32(gain, m[k]), vmulq_f32(leak, vld1q_f32(error.add(4 * k))));
        // f32::clamp for every non-NaN value (and NaN stays NaN).
        vst1q_f32(feedback.add(4 * k), vminq_f32(vmaxq_f32(f, low), high));
    }
}

/// History::reverse for 4 * V columns from `start` (rows `width` apart),
/// from step `steps - 1` down to 0, with later and the last influence in
/// registers:
///
///     later(t)     = fma(1 - alpha, later(t + 1), error(t))
///     influence(t) = fma(alpha * slope(t), later(t), (1 - slope(t)) * influence(t + 1))
///
/// (THRESHOLD * slope is slope exactly, THRESHOLD being 1.)
///
/// Safety: rows 0..steps of 4 * V values from `start` in all three arrays.
#[inline(always)]
pub unsafe fn reverse<const V: usize>(
    slope: *const f32, error: *const f32, influence: *mut f32, width: usize, start: usize, steps: usize, alpha: f32,
) {
    let (mut later, mut next) = ([vdupq_n_f32(0.0); V], [vdupq_n_f32(0.0); V]);
    let (keep, alpha, one) = (vdupq_n_f32(1.0 - alpha), vdupq_n_f32(alpha), vdupq_n_f32(1.0));
    for t in (0..steps).rev() {
        let at = t * width + start;
        for k in 0..V {
            let s = vld1q_f32(slope.add(at + 4 * k));
            later[k] = vfmaq_f32(vld1q_f32(error.add(at + 4 * k)), later[k], keep);
            next[k] = vfmaq_f32(vmulq_f32(vsubq_f32(one, s), next[k]), vmulq_f32(alpha, s), later[k]);
            vst1q_f32(influence.add(at + 4 * k), next[k]);
        }
    }
}

/// row_influence for 4 * V columns: acc plus (or minus, when SUBTRACT) the
/// influence rows (`width` apart) of the steps set in `spikes`, in order,
/// the sums in registers.
///
/// Safety: rows 0..32 of 4 * V values of `influence`; acc covers 4 * V values.
#[inline(always)]
pub unsafe fn influence_rows<const V: usize, const SUBTRACT: bool>(spikes: u32, influence: *const f32, width: usize, acc: *mut f32) {
    let mut sum = [vdupq_n_f32(0.0); V];
    for k in 0..V {
        sum[k] = vld1q_f32(acc.add(4 * k));
    }
    let mut bits = spikes;
    while bits != 0 {
        let row = influence.add(bits.trailing_zeros() as usize * width);
        bits &= bits - 1;
        for k in 0..V {
            let value = vld1q_f32(row.add(4 * k));
            sum[k] = if SUBTRACT { vsubq_f32(sum[k], value) } else { vaddq_f32(sum[k], value) };
        }
    }
    for k in 0..V {
        vst1q_f32(acc.add(4 * k), sum[k]);
    }
}
