/* Causal PC-SNN in C: fast implementation for the 12/3 speed contest.
 *
 *   pcsnn check CHECK.npz CHECK_OUT.npz
 *   pcsnn run   INPUTS.npz RESULT.npz
 *
 * Same model and learning rule as causal_pc.py (see docs/causal_pc_math.md):
 * non-leaky IF neurons with soft reset, low-passed prediction errors, the
 * eligibility gradient -sum_t e_t lambda_t of every synapse, feedback through
 * the current W1^T, and one SGD step per batch. Training gets that gradient
 * from one backward pass over each sample's 32 steps instead of stepping the
 * eligibility forward: the same gradient in another order, which
 * docs/contest.md allows. The small-network check and the full run go
 * through the same functions (sample_prepare, chain_steps, sample_finish,
 * job_thread, spike_counts). The four-step eligibility case needs lambda at
 * every step and uses if_step, surrogate and the step-by-step eligibility
 * (docs/contest.md allows that for training that does not step the
 * eligibility); -DPCSNN_BACKWARD=0 trains with the step-by-step eligibility.
 *
 * Where the speed comes from (details in README.md):
 *  1. float32, 4-lane SIMD (GCC vector extensions: NEON on the Orin), and the
 *     samples of a batch are split over the cores: samples are independent
 *     while the weights are fixed. Each thread takes n / threads samples; the
 *     few left over go to whichever thread is free first and add into their
 *     own slots. All sums are added in a fixed order, so a run is
 *     deterministic. Threads waiting at a barrier spin for about 10 us and
 *     then sleep in the kernel, so a preempted thread is not starved by
 *     spinning ones.
 *  2. Each sample runs its 32 forward steps first and keeps the per-step
 *     voltages and errors; nothing in the forward pass reads the eligibility.
 *     Unrolling the recursion, sum_t e_t lambda_t of a synapse equals
 *     sum_s a(s) B_s with the presynaptic train a(s) = 0 or 1 and, per
 *     postsynaptic neuron, backwards from the last step,
 *     E_s = e_s + (1 - ALPHA) E_{s+1}, B_s = ALPHA g_s E_s + (1 - g_s) B_{s+1}.
 *     So one backward pass per postsynaptic neuron, and each synapse's
 *     gradient is a sum of B over its presynaptic spike times: no
 *     per-synapse state, at most one multiply-add per synapse and step.
 *  3. Inputs with the same spike train get the same gradient (it only depends
 *     on the presynaptic train and the postsynaptic neuron), so each distinct
 *     train is summed once and added to all its pixels. Pixels are multiples
 *     of 1/16, so an image has only about 13 distinct trains among its 33
 *     non-zero pixels; zero pixels never spike and add nothing.
 *  4. A postsynaptic neuron whose error is exactly zero at every step of a
 *     sample has B = 0 at every step and adds exactly zero to its column, so
 *     its column is not computed. A train is zero before its first spike, so
 *     its sum starts there.
 *  5. The sums over a train multiply B by the 0/1 train without branches (two
 *     trains share each load of B), or with many columns add B at the spike
 *     times only; an output column sums all 32 hidden trains at once. (The
 *     step-by-step eligibility keeps its trace as L = lambda / (1 - ALPHA)^t,
 *     which makes the low-pass a plain sum: three FMAs per synapse and step.)
 *  6. Spikes are 0/1, so spikes @ W only adds the rows that fired. The
 *     prediction IF does not see the feedback and runs ahead; the feedback
 *     loops of two samples run interleaved to hide each other's latency.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>

/* ------------------------------------------------------------------ */
/* Model constants (causal_pc.py)                                       */

#define STEPS 32             /* time steps per sample */
#define TEACHER_EVERY 4      /* the correct class spikes at t = 3, 7, ..., 31 */
#define THRESHOLD 1.0f
#define INPUT_GAIN 0.5       /* input neurons receive 0.5 * pixel per step */
#define FEEDBACK_GAIN 8.0f
#define FEEDBACK_LEAK 0.25f
#define FEEDBACK_CLIP 0.5f
#define LEARNING_RATE 1.0f
#define BATCH 64

/* Compiled widths. Real sizes may be smaller (the 3-2-2 check network);
 * the extra lanes have zero weights, never spike and keep zero error. */
#define NI 64                /* max inputs */
#define NH 32                /* hidden width */
#define NO 12                /* outputs, 10 padded to 3 x 4 lanes */
#define HV (NH / 4)          /* 4-lane vectors per hidden layer */
#define OV (NO / 4)          /* 4-lane vectors per output layer */
#define MAX_THREADS 64
#define SLOT (((P_SIZE * 4 + 4095) / 4096 + 1) * 1024)   /* floats between shared-sample slots */

/* Build-time knobs (tune_orin.py tries them on the target):
 *   PCSNN_MAX_THREADS  default thread count cap (the run uses min(CPUs, cap))
 *   PCSNN_INTERLEAVE   2: feedback loops of two samples interleaved, 1: one at a time
 *   PCSNN_PIN          1: pin each thread to its own CPU, 0: leave it to the scheduler
 *   PCSNN_RECIP        1: surrogate slope with a reciprocal estimate + Newton steps
 *                      instead of a division (float32 accuracy; off by default)
 *   PCSNN_NEON_BITS    1: spike masks to bits with one NEON add-across (aarch64)
 *   PCSNN_BACKWARD     1 (default): training gradient by one backward pass over
 *                      each sample's 32 steps (docs/contest.md allows it);
 *                      0: step-by-step eligibility, the order causal_pc.py uses.
 *                      Same gradient up to float32 rounding. */
#ifndef PCSNN_MAX_THREADS
#define PCSNN_MAX_THREADS 8
#endif
#ifndef PCSNN_INTERLEAVE
#define PCSNN_INTERLEAVE 2
#endif
#ifndef PCSNN_PIN
#define PCSNN_PIN 0                  /* measured: with the judge's BLAS threads around, free threads do better */
#endif
#ifndef PCSNN_RECIP
#define PCSNN_RECIP 0
#endif
#ifndef PCSNN_NEON_BITS
#define PCSNN_NEON_BITS 0
#endif
#ifndef PCSNN_BACKWARD
#define PCSNN_BACKWARD 1
#endif

static float ALPHA;          /* 1 - exp(-1/2): error and eligibility low-pass */
static float DECAY;          /* 1 - ALPHA */

/* 4 x float32 vectors: NEON on aarch64, SSE on x86 */
typedef float v4 __attribute__((vector_size(16)));
typedef int32_t vi4 __attribute__((vector_size(16)));
typedef uint32_t vu4 __attribute__((vector_size(16)));

static inline v4 ld4(const float *p) { v4 r; memcpy(&r, p, sizeof r); return r; }
static inline void st4(float *p, v4 v) { memcpy(p, &v, sizeof v); }
static inline v4 splat(float x) { return (v4){x, x, x, x}; }
static inline v4 select4(vi4 m, v4 a, v4 b) { return (v4)((m & (vi4)a) | (~m & (vi4)b)); }
static inline v4 abs4(v4 x) { return (v4)((vi4)x & (vi4){0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff}); }

#if defined(__aarch64__)
#include <arm_neon.h>
static inline v4 max4(v4 a, v4 b) { return (v4)vmaxq_f32((float32x4_t)a, (float32x4_t)b); }
static inline v4 min4(v4 a, v4 b) { return (v4)vminq_f32((float32x4_t)a, (float32x4_t)b); }
#elif defined(__SSE__)
#include <immintrin.h>
static inline v4 max4(v4 a, v4 b) { return (v4)_mm_max_ps((__m128)a, (__m128)b); }
static inline v4 min4(v4 a, v4 b) { return (v4)_mm_min_ps((__m128)a, (__m128)b); }
#else
static inline v4 max4(v4 a, v4 b) { return select4(a > b, a, b); }
static inline v4 min4(v4 a, v4 b) { return select4(a < b, a, b); }
#endif

/* np.clip(x, lo, hi) = minimum(maximum(x, lo), hi) */
static inline v4 clip4(v4 x, float lo, float hi) { return min4(max4(x, splat(lo)), splat(hi)); }

/* Bit 4v+k set when lane k of mask vector v is set. */
static inline uint32_t lane_bits(const vi4 *m, int nv)
{
    vu4 acc = {0, 0, 0, 0};
    for (int v = 0; v < nv; v++) acc |= (vu4)m[v] & ((vu4){1, 2, 4, 8} << (4 * v));
#if PCSNN_NEON_BITS && defined(__aarch64__)
    return vaddvq_u32((uint32x4_t)acc);      /* the lanes hold disjoint bits: add = or */
#else
    return acc[0] | acc[1] | acc[2] | acc[3];
#endif
}

/* ------------------------------------------------------------------ */
/* Neuron, surrogate                                                    */

/* Non-leaky IF neurons with soft reset (4 at a time): add the charge, fire at
 * >= threshold, subtract the threshold. Returns the spikes (0 or 1); *u gets
 * the pre-reset voltage and *fired the spike mask. */
static inline v4 if_step(v4 *voltage, v4 charge, v4 *u, vi4 *fired)
{
    v4 uu = *voltage + charge;
    vi4 m = uu >= splat(THRESHOLD);
    v4 spike = (v4)(m & (vi4)splat(1.0f));
    *voltage = uu - THRESHOLD * spike;
    *u = uu;
    *fired = m;
    return spike;
}

/* Stand-in for d(spike)/d(voltage) at the pre-reset voltage u:
 * 0.5 / (1 + |u - 1| / 0.5)^2, computed as 0.125 / (|u - 1| + 0.5)^2, which
 * rounds identically (the factors of 2 are exact) with one operation less. */
static inline v4 surrogate(v4 u)
{
    v4 a = abs4(u - splat(THRESHOLD)) + splat(0.5f);
    const v4 a2 = a * a;
#if PCSNN_RECIP && defined(__aarch64__)
    float32x4_t r = vrecpeq_f32((float32x4_t)a2);           /* ~8 bits */
    r = vmulq_f32(r, vrecpsq_f32((float32x4_t)a2, r));      /* ~16 bits */
    r = vmulq_f32(r, vrecpsq_f32((float32x4_t)a2, r));      /* ~float32 */
    return splat(0.125f) * (v4)r;
#elif PCSNN_RECIP && defined(__SSE__)
    __m128 r = _mm_rcp_ps((__m128)a2);                        /* ~12 bits */
    r = _mm_mul_ps(r, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps((__m128)a2, r)));
    return splat(0.125f) * (v4)r;
#else
    return splat(0.125f) / a2;
#endif
}

/* ------------------------------------------------------------------ */
/* Data structures                                                      */

/* Parameters in one flat array: w0 rows 0..NI-1, b0 as row NI (the bias is an
 * input that is always 1), then w1 rows 0..NH-1 and b1 as row NH. Gradient
 * sums use the same layout, so the SGD step is one loop. */
#define P_W0 0
#define P_B0 (NI * NH)
#define P_W1 ((NI + 1) * NH)
#define P_B1 (P_W1 + NH * NO)
#define P_SIZE (P_W1 + (NH + 1) * NO)

typedef struct {
    int ni, nh, no;
    float p[P_SIZE] __attribute__((aligned(64)));
    float w1t[NO][NH] __attribute__((aligned(64)));  /* W1^T for the feedback */
} Model;

#define W0(m, i) ((m)->p + P_W0 + (i) * NH)
#define B0(m) ((m)->p + P_B0)
#define W1(m, j) ((m)->p + P_W1 + (j) * NO)
#define B1(m) ((m)->p + P_B1)

/* One input image as groups of pixels with identical spike trains. */
typedef struct {
    uint8_t ngroups;
    uint8_t t0[NI];          /* first spike step of the group */
    uint32_t bits[NI];       /* the group's spike train: bit t = spike at step t */
    uint8_t start[NI + 1];   /* members of group g: member[start[g] .. start[g+1]) */
    uint8_t member[NI];
    uint64_t fire[STEPS];    /* bit g set when group g spikes at step t */
} Code;

/* What one sample's forward pass leaves behind (prediction path, per-step
 * voltages and errors) and the state of its feedback loop. */
typedef struct {
    float q[STEPS][NH] __attribute__((aligned(64)));  /* hidden charge (input + bias) */
    float sp[STEPS][NH] __attribute__((aligned(64))); /* prediction spikes */
    float up[STEPS][NH] __attribute__((aligned(64))); /* prediction pre-reset voltage */
    float eh[STEPS][NH] __attribute__((aligned(64))); /* hidden error trace */
    float uo[STEPS][NO] __attribute__((aligned(64))); /* output pre-reset voltage */
    float eo[STEPS][NO] __attribute__((aligned(64))); /* output error trace */
    float go[STEPS][NO] __attribute__((aligned(64))); /* output surrogate slope */
    v4 vr[HV], ehv[HV], fb[HV];                       /* representation voltage, error, feedback */
    v4 sqh[HV], sqo[OV];                              /* sum_t e^2 per neuron */
    v4 vo[OV], eov[OV], target[OV];
    uint32_t spk[STEPS];                              /* representation spikes of each step */
    uint32_t seen, first[STEPS], new_steps;           /* hidden neurons by first spike step */
} Sample;

/* Per-thread state: gradient sums and scratch. */
typedef struct {
    float grad[P_SIZE] __attribute__((aligned(64)));  /* sum of e * lambda (= -gradient) */
    float *out;                                       /* where sample_finish adds: grad or a shared slot */
    double energy;
    float wg[NI][NH] __attribute__((aligned(64)));    /* summed input weights per group */
    /* eligibility inputs for the active postsynaptic columns, packed */
    float om[STEPS + 1][NH] __attribute__((aligned(64)));  /* om[t] = 1 - g(t-1) */
    float be[STEPS][NH] __attribute__((aligned(64)));      /* ALPHA g(t) / DECAY^t */
    float er[STEPS][NH] __attribute__((aligned(64)));      /* e(t) DECAY^t */
    float acc[NI + 1][NH] __attribute__((aligned(64)));    /* per-row sums of e * lambda */
    float full[NI + 1][NH] __attribute__((aligned(64)));   /* the same, unpacked to all columns */
    float train[NI + 1][STEPS] __attribute__((aligned(64))); /* presynaptic trains as 0.0 / 1.0 */
    Model local;                                           /* private copy of this batch's weights */
    Sample s[2];                                           /* two samples side by side */
} Work;

static float decay_pow[STEPS], decay_inv[STEPS];  /* DECAY^t and DECAY^-t */

/* ------------------------------------------------------------------ */
/* Input encoding                                                       */

/* Input IF neurons get 0.5 * x every step (in double, like the reference);
 * pixels with the same 32-step spike train form one group. Groups are kept in
 * order of their first spike. */
static void encode(const double *x, int ni, Code *code)
{
    uint32_t train[NI], bits[NI];
    for (int i = 0; i < ni; i++) {
        double v = 0.0;
        uint32_t b = 0;
        double charge = INPUT_GAIN * x[i];
        for (int t = 0; t < STEPS; t++) {
            double u = v + charge;
            if (u >= 1.0) { b |= 1u << t; v = u - 1.0; } else v = u;
        }
        train[i] = b;
    }
    int n = 0;
    for (int i = 0; i < ni; i++) {
        if (!train[i]) continue;             /* never spikes: zero eligibility, zero charge */
        int g = 0;
        while (g < n && bits[g] != train[i]) g++;
        if (g == n) bits[n++] = train[i];
    }
    /* order groups by first spike (insertion sort, stable) */
    for (int g = 1; g < n; g++) {
        uint32_t b = bits[g];
        int k = g;
        while (k > 0 && __builtin_ctz(bits[k - 1]) > __builtin_ctz(b)) { bits[k] = bits[k - 1]; k--; }
        bits[k] = b;
    }
    code->ngroups = (uint8_t)n;
    int k = 0;
    for (int g = 0; g < n; g++) {
        code->bits[g] = bits[g];
        code->t0[g] = (uint8_t)__builtin_ctz(bits[g]);
        code->start[g] = (uint8_t)k;
        for (int i = 0; i < ni; i++)
            if (train[i] == bits[g]) code->member[k++] = (uint8_t)i;
    }
    code->start[n] = (uint8_t)k;
    for (int t = 0; t < STEPS; t++) {
        uint64_t f = 0;
        for (int g = 0; g < n; g++) f |= (uint64_t)((bits[g] >> t) & 1u) << g;
        code->fire[t] = f;
    }
}

/* Summed input weights of each group (rows of W0 for pixels that spike together). */
static void group_weights(const Model *m, const Code *code, float (*wg)[NH])
{
    for (int g = 0; g < code->ngroups; g++) {
        v4 s[HV];
        const float *first = W0(m, code->member[code->start[g]]);
        for (int v = 0; v < HV; v++) s[v] = ld4(first + 4 * v);
        for (int k = code->start[g] + 1; k < code->start[g + 1]; k++) {
            const float *row = W0(m, code->member[k]);
            for (int v = 0; v < HV; v++) s[v] += ld4(row + 4 * v);
        }
        for (int v = 0; v < HV; v++) st4(wg[g] + 4 * v, s[v]);
    }
}

/* Hidden charge of step t: bias plus the summed weights of the groups that spike now. */
static inline void hidden_charge(const Model *m, const Code *code, const float (*wg)[NH], int t, v4 *q)
{
    const float *b0 = B0(m);
    for (int v = 0; v < HV; v++) q[v] = ld4(b0 + 4 * v);
    for (uint64_t f = code->fire[t]; f; f &= f - 1) {
        const float *row = wg[__builtin_ctzll(f)];
        for (int v = 0; v < HV; v++) q[v] += ld4(row + 4 * v);
    }
}

/* Output charge: bias plus the W1 rows of the hidden neurons that fired. */
static inline void output_charge(const Model *m, uint32_t fired, v4 *qo)
{
    const float *b1 = B1(m);
    for (int v = 0; v < OV; v++) qo[v] = ld4(b1 + 4 * v);
    for (uint32_t s = fired; s; s &= s - 1) {
        const float *row = W1(m, __builtin_ctz(s));
        for (int v = 0; v < OV; v++) qo[v] += ld4(row + 4 * v);
    }
}

/* ------------------------------------------------------------------ */
/* Spike trains                                                         */

#if !PCSNN_BACKWARD
/* 32 x 32 bit-matrix transpose: bit c of a[r] <-> bit r of a[c]. */
static void transpose32(uint32_t a[32])
{
    uint32_t m = 0x0000FFFFu;
    for (int j = 16; j != 0; j >>= 1, m ^= m << j)
        for (int k = 0; k < 32; k = (k + j + 1) & ~j) {
            uint32_t t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
        }
}
#endif

/* Four steps of a spike train as floats, indexed by 4 bits of the train. */
static float nibble[16][4] __attribute__((aligned(64)));

static void init_tables(void)
{
    for (int b = 0; b < 16; b++)
        for (int k = 0; k < 4; k++) nibble[b][k] = (float)((b >> k) & 1);
}

/* 32-bit spike train -> 32 floats (0.0 or 1.0), by table lookups. */
static inline void expand_train(uint32_t bits, float *out)
{
    for (int t = 0; t < STEPS; t += 4) st4(out + t, ld4(nibble[(bits >> t) & 15]));
}

/* ------------------------------------------------------------------ */
/* Eligibility                                                          */

/* Forward eligibility of the synapses from nr presynaptic rows (spike trains
 * train[r][t] = 0 or 1) onto the packed postsynaptic columns, 4 per vector. Per step t,
 * for every synapse, causal_pc.Eligibility.update is
 *     d   = p + a_t                (p = d - g d of the step before, so d = om[t] d + a_t)
 *     lam = lam + ALPHA (g d - lam) = DECAY lam + ALPHA g d
 *     sum += e lam                 (the gradient is -sum; the sign is applied at SGD)
 * The trace is kept as L = lam / DECAY^t, which turns the low-pass into a
 * plain sum (all terms are >= 0, so nothing cancels):
 *     L   += (ALPHA g / DECAY^t) d = be[t] d
 *     sum += (e DECAY^t) L         = er[t] L
 * Before a row's first spike its state is exactly zero, so the loop starts at
 * the row's first spike. Rows must come in order of first spike; two or four
 * run side by side when there are few columns, to keep both FP pipes busy. rec[r],
 * when not NULL, receives lambda = L DECAY^t at every step (row stride NH). */
static inline __attribute__((always_inline)) void
eligibility_rows(const int nr, const int nv, int t0, int nsteps, const float *const *train,
                 const Work *w, float *const *acc, float *const *rec)
{
    v4 d[4][8], L[4][8], sum[4][8];
    const v4 zero = splat(0.0f);
    for (int r = 0; r < nr; r++)
        for (int v = 0; v < nv; v++) d[r][v] = L[r][v] = sum[r][v] = zero;
    for (int t = t0; t < nsteps; t++) {
        const float *om = w->om[t], *be = w->be[t], *er = w->er[t];
        for (int v = 0; v < nv; v++) {
            const v4 o = ld4(om + 4 * v), b = ld4(be + 4 * v), e = ld4(er + 4 * v);
            for (int r = 0; r < nr; r++) {
                d[r][v] = splat(train[r][t]) + o * d[r][v];   /* a_t loaded straight into the FMA */
                L[r][v] += b * d[r][v];
                sum[r][v] += e * L[r][v];
                if (rec && rec[r]) st4(rec[r] + t * NH + 4 * v, L[r][v] * decay_pow[t]);
            }
        }
    }
    for (int r = 0; r < nr; r++)
        for (int v = 0; v < nv; v++) st4(acc[r] + 4 * v, sum[r][v]);
}

/* Eligibility of one layer for one sample.
 *   cols[0..ncols): postsynaptic neurons to compute (all others have zero
 *                   error at every step, so their terms are exactly zero)
 *   u, err:         pre-reset voltage (or, if !voltage, the surrogate slope
 *                   already) and error trace per step, row stride ld
 *   rows:           presynaptic rows in order of first spike t0, train bits
 * Writes sum_t e * lambda of row r, packed column k to w->acc[r][k]. */
static inline __attribute__((always_inline)) void
eligibility(int nsteps, int ncols, const int *cols, const int voltage, const float *u, const float *err,
            int ld, int nrows, const uint8_t *t0, const uint32_t *bits, Work *w, float *rec)
{
    const int npad = (ncols + 3) & ~3, nv = npad / 4;
    /* gather the active columns 4 at a time straight into registers, then the
     * surrogate slope; padding lanes repeat the first column (their sums are
     * never read) */
    int c[NH + 3];
    for (int k = 0; k < npad; k++) c[k] = k < ncols ? cols[k] : cols[0];
    for (int k = 0; k < npad; k++) w->om[0][k] = 0.0f;
    for (int t = 0; t < nsteps; t++) {
        const float *ut = u + t * ld, *et = err + t * ld;
        float *om = w->om[t + 1], *be = w->be[t], *er = w->er[t];
        const float bscale = ALPHA * decay_inv[t], escale = decay_pow[t];
        for (int v = 0; v < nv; v++) {
            const int *cv = c + 4 * v;
            const v4 uu = {ut[cv[0]], ut[cv[1]], ut[cv[2]], ut[cv[3]]};
            const v4 ee = {et[cv[0]], et[cv[1]], et[cv[2]], et[cv[3]]};
            v4 g = voltage ? surrogate(uu) : uu;
            st4(om + 4 * v, splat(1.0f) - g);
            st4(be + 4 * v, bscale * g);
            st4(er + 4 * v, escale * ee);
        }
    }
    /* presynaptic trains as 0.0 / 1.0 floats */
    for (int r = 0; r < nrows; r++) expand_train(bits[r], w->train[r]);
    int r = 0;
    if (nv == 1)
        for (; r + 3 < nrows; r += 4) {
            const float *b4[4] = {w->train[r], w->train[r + 1], w->train[r + 2], w->train[r + 3]};
            float *a4[4] = {w->acc[r], w->acc[r + 1], w->acc[r + 2], w->acc[r + 3]};
            float *r4[4];
            for (int k = 0; k < 4; k++) r4[k] = rec ? rec + (r + k) * STEPS * NH : NULL;
            eligibility_rows(4, 1, t0[r], nsteps, b4, w, a4, rec ? r4 : NULL);
        }
    if (nv <= 3)
        for (; r + 1 < nrows; r += 2) {
            const float *b2[2] = {w->train[r], w->train[r + 1]};
            float *a2[2] = {w->acc[r], w->acc[r + 1]};
            float *r2[2] = {rec ? rec + r * STEPS * NH : NULL, rec ? rec + (r + 1) * STEPS * NH : NULL};
            switch (nv) {
            case 1: eligibility_rows(2, 1, t0[r], nsteps, b2, w, a2, rec ? r2 : NULL); break;
            case 2: eligibility_rows(2, 2, t0[r], nsteps, b2, w, a2, rec ? r2 : NULL); break;
            default: eligibility_rows(2, 3, t0[r], nsteps, b2, w, a2, rec ? r2 : NULL); break;
            }
        }
    for (; r < nrows; r++) {
        float *a1[1] = {w->acc[r]}, *r1[1] = {rec ? rec + r * STEPS * NH : NULL};
        const float *b1[1] = {w->train[r]};
        switch (nv) {
        case 1: eligibility_rows(1, 1, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 2: eligibility_rows(1, 2, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 3: eligibility_rows(1, 3, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 4: eligibility_rows(1, 4, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 5: eligibility_rows(1, 5, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 6: eligibility_rows(1, 6, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 7: eligibility_rows(1, 7, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        case 8: eligibility_rows(1, 8, t0[r], nsteps, b1, w, a1, rec ? r1 : NULL); break;
        default: break;
        }
    }
}

#if PCSNN_BACKWARD
/* ------------------------------------------------------------------ */
/* Training gradient: one backward pass over the window                 */

/* Unrolling the eligibility recursion above, sum_t e_t lambda_t of a
 * presynaptic train a equals sum_s a(s) B_s, where per postsynaptic neuron,
 * backwards from the last step (zero after the window),
 *     E_s = e_s + DECAY E_{s+1}
 *     B_s = ALPHA g_s E_s + (1 - g_s) B_{s+1}
 * Writes B_t of the packed columns to w->be[t]. */
static inline __attribute__((always_inline)) void
reverse_cols(const int nv, int nsteps, const int *c, const int voltage, const float *u, const float *err, int ld, Work *w)
{
    v4 E[8], B[8];
    for (int v = 0; v < nv; v++) E[v] = B[v] = splat(0.0f);
    for (int t = nsteps - 1; t >= 0; t--) {
        const float *ut = u + t * ld, *et = err + t * ld;
        for (int v = 0; v < nv; v++) {
            const int *cv = c + 4 * v;
            const v4 uu = {ut[cv[0]], ut[cv[1]], ut[cv[2]], ut[cv[3]]};
            const v4 ee = {et[cv[0]], et[cv[1]], et[cv[2]], et[cv[3]]};
            const v4 g = voltage ? surrogate(uu) : uu;
            E[v] = ee + DECAY * E[v];
            B[v] = (ALPHA * g) * E[v] + (splat(1.0f) - g) * B[v];
            st4(w->be[t] + 4 * v, B[v]);
        }
    }
}

static inline __attribute__((always_inline)) int
reverse_sweep(int nsteps, int ncols, const int *cols, const int voltage, const float *u, const float *err, int ld, Work *w)
{
    const int npad = (ncols + 3) & ~3, nv = npad / 4;
    int c[NH + 3];
    for (int k = 0; k < npad; k++) c[k] = k < ncols ? cols[k] : cols[0];
    switch (nv) {
    case 1: reverse_cols(1, nsteps, c, voltage, u, err, ld, w); break;
    case 2: reverse_cols(2, nsteps, c, voltage, u, err, ld, w); break;
    case 3: reverse_cols(3, nsteps, c, voltage, u, err, ld, w); break;
    case 4: reverse_cols(4, nsteps, c, voltage, u, err, ld, w); break;
    case 5: reverse_cols(5, nsteps, c, voltage, u, err, ld, w); break;
    case 6: reverse_cols(6, nsteps, c, voltage, u, err, ld, w); break;
    case 7: reverse_cols(7, nsteps, c, voltage, u, err, ld, w); break;
    default: reverse_cols(8, nsteps, c, voltage, u, err, ld, w); break;
    }
    return nv;
}

/* acc[r] = sum_t train[r][t] B_t for every row, rows in order of first
 * spike, two rows sharing each load of B_t; no data-dependent branches */
static inline __attribute__((always_inline)) void
dense_sums(const int nv, int nrows, const uint8_t *t0, Work *w)
{
    int r = 0;
    for (; r + 1 < nrows; r += 2) {
        v4 a0[4], a1[4];
        for (int v = 0; v < nv; v++) a0[v] = a1[v] = splat(0.0f);
        const float *x0 = w->train[r], *x1 = w->train[r + 1];
        for (int t = t0[r]; t < STEPS; t++) {
            const float *bt = w->be[t];
            for (int v = 0; v < nv; v++) {
                const v4 b = ld4(bt + 4 * v);
                a0[v] += splat(x0[t]) * b;
                a1[v] += splat(x1[t]) * b;
            }
        }
        for (int v = 0; v < nv; v++) { st4(w->acc[r] + 4 * v, a0[v]); st4(w->acc[r + 1] + 4 * v, a1[v]); }
    }
    for (; r < nrows; r++) {
        v4 a0[4];
        for (int v = 0; v < nv; v++) a0[v] = splat(0.0f);
        const float *x0 = w->train[r];
        for (int t = t0[r]; t < STEPS; t++)
            for (int v = 0; v < nv; v++) a0[v] += splat(x0[t]) * ld4(w->be[t] + 4 * v);
        for (int v = 0; v < nv; v++) st4(w->acc[r] + 4 * v, a0[v]);
    }
}

/* acc = sum of B_t over the spike times in bits */
static inline void sum_over_train(int nv, uint32_t bits, const Work *w, float *acc)
{
    v4 a[8];
    for (int v = 0; v < nv; v++) a[v] = splat(0.0f);
    for (; bits; bits &= bits - 1) {
        const float *bt = w->be[__builtin_ctz(bits)];
        for (int v = 0; v < nv; v++) a[v] += ld4(bt + 4 * v);
    }
    for (int v = 0; v < nv; v++) st4(acc + 4 * v, a[v]);
}

#endif

/* ------------------------------------------------------------------ */
/* One training sample                                                  */

/* The prediction IF never sees the feedback, so its whole 32-step run (and
 * the hidden charge it shares with the representation) comes first. */
static void sample_prepare(const Model *m, const Code *code, int label, Work *w, Sample *s)
{
    group_weights(m, code, w->wg);
    const v4 zero = splat(0.0f);
    v4 vp[HV];
    for (int v = 0; v < HV; v++) vp[v] = zero;
    for (int t = 0; t < STEPS; t++) {
        v4 q[HV];
        hidden_charge(m, code, (const float (*)[NH])w->wg, t, q);
        for (int v = 0; v < HV; v++) {
            v4 up;
            vi4 mp;
            v4 sp = if_step(&vp[v], q[v], &up, &mp);
            st4(s->q[t] + 4 * v, q[v]);
            st4(s->sp[t] + 4 * v, sp);
            st4(s->up[t] + 4 * v, up);
        }
    }
    for (int v = 0; v < HV; v++) {
        s->vr[v] = s->ehv[v] = s->fb[v] = s->sqh[v] = zero;
    }
    float onehot[NO] = {0};
    onehot[label] = 1.0f;
    for (int v = 0; v < OV; v++) {
        s->vo[v] = s->eov[v] = s->sqo[v] = zero;
        s->target[v] = ld4(onehot + 4 * v);
    }
    s->seen = 0;
    s->new_steps = 0;
}

/* Step t of the loop that does depend on the feedback, in three phases so
 * that several samples can be interleaved phase by phase.
 * 1. hidden representation (charge + last step's feedback) and its error */
static inline __attribute__((always_inline)) uint32_t chain_hidden(Sample *s, int t)
{
    vi4 fired[HV];
    for (int v = 0; v < HV; v++) {
        v4 ur;
        const v4 sp = ld4(s->sp[t] + 4 * v);
        v4 sr = if_step(&s->vr[v], ld4(s->q[t] + 4 * v) + s->fb[v], &ur, &fired[v]);
        v4 e = s->ehv[v] + ALPHA * ((sr - sp) - s->ehv[v]);
        s->ehv[v] = e;
        st4(s->eh[t] + 4 * v, e);
        s->sqh[v] += e * e;
    }
    const uint32_t spikes = lane_bits(fired, HV);
    s->spk[t] = spikes;
#if !PCSNN_BACKWARD                          /* the step-by-step layer 1 wants rows by first spike */
    s->first[t] = spikes & ~s->seen;
    s->new_steps |= (uint32_t)(s->first[t] != 0) << t;
    s->seen |= spikes;
#endif
    return spikes;
}

/* 2. output IF, teacher at t = 3, 7, ..., output error; returns the outputs
 *    whose 8 e_y g_y (in sent) is non-zero */
static inline __attribute__((always_inline)) uint32_t
chain_output(const Model *m, Sample *s, int t, uint32_t spikes, float *sent)
{
    const v4 zero = splat(0.0f);
    v4 qo[OV];
    output_charge(m, spikes, qo);
    const int teach = t % TEACHER_EVERY == TEACHER_EVERY - 1;
    vi4 live[OV];
    for (int v = 0; v < OV; v++) {
        v4 uo;
        vi4 mo;
        v4 so = if_step(&s->vo[v], qo[v], &uo, &mo);
        v4 e = s->eov[v] + ALPHA * (((teach ? s->target[v] : zero) - so) - s->eov[v]);
        s->eov[v] = e;
        st4(s->eo[t] + 4 * v, e);
        st4(s->uo[t] + 4 * v, uo);
        s->sqo[v] += e * e;
        const v4 slope = surrogate(uo);
        st4(s->go[t] + 4 * v, slope);
        v4 g = (FEEDBACK_GAIN * e) * slope;           /* gain 8 is a power of 2: exact */
        st4(sent + 4 * v, g);
        live[v] = g != zero;
    }
    return lane_bits(live, OV);
}

/* 3. feedback for the next step through the current W1^T:
 *    clip(8 (e_y g_y) W1^T - 0.25 e_h), summed from the leak term */
static inline __attribute__((always_inline)) void
chain_feedback(const Model *m, Sample *s, const float *sent, uint32_t live)
{
    v4 msg[HV];
    for (int v = 0; v < HV; v++) msg[v] = -FEEDBACK_LEAK * s->ehv[v];
    for (uint32_t b = live; b; b &= b - 1) {
        const int o = __builtin_ctz(b);
        const float *row = m->w1t[o];
        for (int v = 0; v < HV; v++) msg[v] += sent[o] * ld4(row + 4 * v);
    }
    for (int v = 0; v < HV; v++) s->fb[v] = clip4(msg[v], -FEEDBACK_CLIP, FEEDBACK_CLIP);
}

/* Step t for k independent samples, interleaved phase by phase so one
 * sample's work fills another's latency. */
static inline __attribute__((always_inline)) void
chain_steps(const int k, const Model *m, Sample *s, int t)
{
    uint32_t spikes[2], live[2];
    float sent[2][NO];
    for (int i = 0; i < k; i++) spikes[i] = chain_hidden(&s[i], t);
    for (int i = 0; i < k; i++) live[i] = chain_output(m, &s[i], t, spikes[i], sent[i]);
    for (int i = 0; i < k; i++) chain_feedback(m, &s[i], sent[i], live[i]);
}

/* Both layers' gradients of a finished sample; adds its sum_t e * lambda to
 * w->out and returns its energy terms sum_t 0.5 (|e_h|^2 + |e_y|^2). */
static float sample_finish(const Code *code, Sample *s, Work *w)
{
    v4 sq = splat(0.0f);
    for (int v = 0; v < HV; v++) sq += s->sqh[v];
    for (int v = 0; v < OV; v++) sq += s->sqo[v];
    const float energy = (sq[0] + sq[1]) + (sq[2] + sq[3]);

    /* Layer 0: the bias row, then groups of identical input trains, onto the
     * hidden neurons whose error was non-zero at some step (sum of e^2 > 0;
     * a non-zero error is never below 1e-8, so its square cannot underflow). */
    const v4 zero = splat(0.0f);
    vi4 active[HV];
    for (int v = 0; v < HV; v++) active[v] = s->sqh[v] > zero;
    int cols[NH], ncols = 0;
    for (uint32_t b = lane_bits(active, HV); b; b &= b - 1) cols[ncols++] = __builtin_ctz(b);
    if (ncols) {
        uint8_t t0[NI + 1];
        uint32_t bits[NI + 1];
        const int ng = code->ngroups;
        t0[0] = 0;
        bits[0] = ~0u;                              /* the bias input is always 1 */
        memcpy(t0 + 1, code->t0, ng);
        memcpy(bits + 1, code->bits, ng * sizeof(uint32_t));
#if PCSNN_BACKWARD
        const int nv = reverse_sweep(STEPS, ncols, cols, 1, &s->up[0][0], &s->eh[0][0], NH, w);
        for (int r = 0; r <= ng; r++) expand_train(bits[r], w->train[r]);
        switch (nv) {
        case 1: dense_sums(1, ng + 1, t0, w); break;
        case 2: dense_sums(2, ng + 1, t0, w); break;
        case 3: dense_sums(3, ng + 1, t0, w); break;
        case 4: dense_sums(4, ng + 1, t0, w); break;
        default: for (int r = 0; r <= ng; r++) sum_over_train(nv, bits[r], w, w->acc[r]); break;
        }
#else
        eligibility(STEPS, ncols, cols, 1, &s->up[0][0], &s->eh[0][0], NH, ng + 1, t0, bits, w, NULL);
#endif
        /* unpack every row to all 32 columns (scalar stores), then add the rows
         * to the bias and to each member pixel 4 columns at a time */
        for (int r = 0; r <= ng; r++) {
            for (int v = 0; v < HV; v++) st4(w->full[r] + 4 * v, zero);
            for (int c = 0; c < ncols; c++) w->full[r][cols[c]] = w->acc[r][c];
        }
        float *bias = w->out + P_B0;
        for (int v = 0; v < HV; v++) st4(bias + 4 * v, ld4(bias + 4 * v) + ld4(w->full[0] + 4 * v));
        for (int g = 0; g < ng; g++) {
            v4 a[HV];
            for (int v = 0; v < HV; v++) a[v] = ld4(w->full[g + 1] + 4 * v);
            for (int k = code->start[g]; k < code->start[g + 1]; k++) {
                float *row = w->out + P_W0 + code->member[k] * NH;
                for (int v = 0; v < HV; v++) st4(row + 4 * v, ld4(row + 4 * v) + a[v]);
            }
        }
    }

    /* Layer 1: the bias row, then the hidden neurons that fired (in order of
     * first spike), onto the outputs whose error was non-zero at some step. */
    vi4 oactive[OV];
    for (int v = 0; v < OV; v++) oactive[v] = s->sqo[v] > zero;
    int ocols[NO], nout = 0;
    for (uint32_t b = lane_bits(oactive, OV); b; b &= b - 1) ocols[nout++] = __builtin_ctz(b);
#if PCSNN_BACKWARD
    if (nout) {
        const int nv = reverse_sweep(STEPS, nout, ocols, 0, &s->go[0][0], &s->eo[0][0], NO, w);
        /* for each active output column k: acc over the 32 hidden neurons at once,
         * acc[j] = sum_t spike_j(t) B_t[k]; bias: sum_t B_t[k] */
        (void)nv;
        for (int k = 0; k < nout; k++) {
            v4 acc[HV];
            for (int v = 0; v < HV; v++) acc[v] = splat(0.0f);
            float bias = 0.0f;
            for (int t = 0; t < STEPS; t++) {
                const float b = w->be[t][k];
                const uint32_t m = s->spk[t];
                bias += b;
                for (int v = 0; v < HV; v++) acc[v] += ld4(nibble[(m >> (4 * v)) & 15]) * b;
            }
            float a[NH];
            for (int v = 0; v < HV; v++) st4(a + 4 * v, acc[v]);
            const int o = ocols[k];
            for (int j = 0; j < NH; j++) w->out[P_W1 + j * NO + o] += a[j];
            w->out[P_W1 + NH * NO + o] += bias;
        }
    }
#else
    if (nout) {
        uint32_t trains[NH];                        /* spike train of each hidden neuron */
        memcpy(trains, s->spk, sizeof trains);
        transpose32(trains);
        uint8_t t0[NH + 1];
        uint32_t bits[NH + 1];
        int src[NH + 1], nrows = 1;
        t0[0] = 0;
        bits[0] = ~0u;
        src[0] = NH;                                /* bias row */
        for (uint32_t steps = s->new_steps; steps; steps &= steps - 1) {
            const int t = __builtin_ctz(steps);
            for (uint32_t b = s->first[t]; b; b &= b - 1) {
                const int j = __builtin_ctz(b);
                t0[nrows] = (uint8_t)t;
                bits[nrows] = trains[j];
                src[nrows++] = j;
            }
        }
        eligibility(STEPS, nout, ocols, 0, &s->go[0][0], &s->eo[0][0], NO, nrows, t0, bits, w, NULL);
        for (int r = 0; r < nrows; r++) {
            float *dst = w->out + P_W1 + src[r] * NO;
            for (int c = 0; c < nout; c++) dst[ocols[c]] += w->acc[r][c];
        }
    }
#endif
    return 0.5f * energy;
}

/* k = 1 or 2 samples: 32 steps each with the batch's fixed weights (feedback
 * loops interleaved), then each sample's gradient. */
static inline __attribute__((always_inline)) double
train_group(const int k, const Model *m, const Code *codes, const int *labels, const int *idx, Work *w)
{
    for (int i = 0; i < k; i++) sample_prepare(m, &codes[idx[i]], labels[idx[i]], w, &w->s[i]);
    for (int t = 0; t < STEPS; t++) chain_steps(k, m, w->s, t);
    double energy = 0.0;
    for (int i = 0; i < k; i++) energy += sample_finish(&codes[idx[i]], &w->s[i], w);
    return energy;
}

/* This thread's samples of a batch: in pairs, the odd one alone. (Groups of
 * three were slower in practice: more register spills, and some buffer
 * placements made them much slower.) */
static double train_samples(const Model *m, const Code *codes, const int *labels, const int *idx,
                            int count, Work *w)
{
    double energy = 0.0;
    int i = 0;
    if (PCSNN_INTERLEAVE == 2)
        for (; i + 1 < count; i += 2) energy += train_group(2, m, codes, labels, idx + i, w);
    for (; i < count; i++) energy += train_group(1, m, codes, labels, idx + i, w);
    return energy;
}

/* ------------------------------------------------------------------ */
/* Free inference                                                       */

/* No teacher, no feedback: input IF -> hidden IF -> output IF; returns the
 * output spike counts over 32 steps. */
static void spike_counts(const Model *m, const Code *code, float (*wg)[NH], float *counts)
{
    group_weights(m, code, wg);
    const v4 zero = splat(0.0f);
    v4 vh[HV], vo[OV], cnt[OV];
    for (int v = 0; v < HV; v++) vh[v] = zero;
    for (int v = 0; v < OV; v++) vo[v] = cnt[v] = zero;
    for (int t = 0; t < STEPS; t++) {
        v4 q[HV], qo[OV], u;
        vi4 fired[HV], mo;
        hidden_charge(m, code, (const float (*)[NH])wg, t, q);
        for (int v = 0; v < HV; v++) if_step(&vh[v], q[v], &u, &fired[v]);
        output_charge(m, lane_bits(fired, HV), qo);
        for (int v = 0; v < OV; v++) cnt[v] += if_step(&vo[v], qo[v], &u, &mo);
    }
    for (int v = 0; v < OV; v++) st4(counts + 4 * v, cnt[v]);
}

/* Class with the most output spikes; ties (and silence) go to the smallest index. */
static int argmax_counts(const float *counts, int no)
{
    int best = 0;
    for (int o = 1; o < no; o++)
        if (counts[o] > counts[best]) best = o;
    return best;
}

/* ------------------------------------------------------------------ */
/* Threads                                                              */

typedef struct {
    _Alignas(64) atomic_int count;
    _Alignas(64) atomic_int sense;
    atomic_int sleepers;
    int n;
} Barrier;

static inline void cpu_relax(void)
{
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static void barrier_wait(Barrier *b, int *local_sense)
{
    int s = !*local_sense;
    *local_sense = s;
    if (atomic_fetch_add_explicit(&b->count, 1, memory_order_acq_rel) == b->n - 1) {
        atomic_store_explicit(&b->count, 0, memory_order_relaxed);
        atomic_store(&b->sense, s);
        if (atomic_load(&b->sleepers))
            syscall(SYS_futex, (int *)&b->sense, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        return;
    }
    /* Spin for about 10 us (waits are normally a few us), then sleep in the
     * kernel until the last thread arrives. A spinning thread never gives its
     * core away, so when another program (or the judge's own BLAS threads)
     * wants a core, a preempted thread of ours would wait behind spinners. */
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (unsigned spins = 1; atomic_load_explicit(&b->sense, memory_order_acquire) != s; spins++) {
        cpu_relax();
        if ((spins & 255) == 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            if ((now.tv_sec - t0.tv_sec) * 1000000000L + (now.tv_nsec - t0.tv_nsec) > 10000) break;
        }
    }
    if (atomic_load_explicit(&b->sense, memory_order_acquire) == s) return;
    atomic_fetch_add(&b->sleepers, 1);
    while (atomic_load(&b->sense) != s)    /* returns at once if sense already changed */
        syscall(SYS_futex, (int *)&b->sense, FUTEX_WAIT_PRIVATE, !s, NULL, NULL, 0);
    atomic_fetch_sub(&b->sleepers, 1);
}

/* Everything one run needs; all threads execute job_thread() on it. */
typedef struct {
    Model *model;
    /* training set */
    int n_train;
    const double *x_train;
    const int *labels;
    Code *codes;
    const int *order;        /* epochs x count sample indices */
    int epochs, count;
    /* evaluation set: free inference after training */
    int n_eval;
    const double *x_eval;
    Code *eval_codes;
    float (*eval_counts)[NO];
    /* threads */
    int nthreads;
    Work **work;
    float *slots;            /* MAX_THREADS gradient slots for the shared samples, SLOT floats apart */
    double slot_energy[MAX_THREADS];
    atomic_int *claims;      /* per batch: shared samples taken so far */
    Barrier barrier;
    int cpus[MAX_THREADS];
    double last_energy;      /* energy / (n * STEPS) of the last batch */
} Job;

typedef struct { Job *job; int tid; } ThreadArg;

static void pin_thread(Job *job, int tid)
{
    if (job->cpus[tid] < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(job->cpus[tid], &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);  /* best effort */
}

static void *job_thread(void *arg)
{
    Job *job = ((ThreadArg *)arg)->job;
    const int tid = ((ThreadArg *)arg)->tid, nt = job->nthreads;
    Model *m = job->model;
    Work *w = job->work[tid];
    int sense = 0;
    pin_thread(job, tid);
    memset(w, 0, sizeof *w);                 /* first touch by the thread that uses it */

    /* encode the inputs once per run, split over the threads */
    const int ni = m->ni;
    for (int k = tid; k < job->n_train; k += nt) encode(job->x_train + (size_t)k * ni, ni, &job->codes[k]);
    for (int k = tid; k < job->n_eval; k += nt) encode(job->x_eval + (size_t)k * ni, ni, &job->eval_codes[k]);
    barrier_wait(&job->barrier, &sense);

    /* this thread's slice of the parameter vector for the SGD step, in whole
     * 64-byte lines (16 floats) */
    const int lines = (P_SIZE + 15) / 16;
    const int lo = 16 * (int)((long)lines * tid / nt);
    const int hi = tid == nt - 1 ? P_SIZE : 16 * (int)((long)lines * (tid + 1) / nt);

    int batch_no = 0;
    for (int epoch = 0; epoch < job->epochs; epoch++) {
        const int *order = job->order + (size_t)epoch * job->count;
        for (int start = 0; start < job->count; start += BATCH) {
            const int n = job->count - start < BATCH ? job->count - start : BATCH;
            /* 1. this thread's samples of the batch, with the batch's fixed weights.
             *    The weights were just written by all threads; one streaming copy
             *    into a private buffer beats scattered cache misses later. */
            memcpy(&w->local, m, sizeof *m);
            memset(w->grad, 0, sizeof w->grad);
            w->out = w->grad;
            /* every thread first takes n / nt samples (positions tid, tid + nt, ...) */
            const int each = n / nt, shared = n - each * nt;
            int idx[BATCH], count = 0;
            for (int k = tid; k < each * nt; k += nt) idx[count++] = order[start + k];
            const double energy = count ? train_samples(&w->local, job->codes, job->labels, idx, count, w) : 0.0;
            w->energy = energy;
            /* the remaining samples go to whichever thread is free first; each one
             * adds into its own slot, so the sums do not depend on who took it */
            for (;;) {
                const int e = atomic_fetch_add_explicit(&job->claims[batch_no], 1, memory_order_relaxed);
                if (e >= shared) break;
                float *slot = job->slots + (size_t)e * SLOT;
                memset(slot, 0, P_SIZE * sizeof(float));
                w->out = slot;
                const int id = order[start + each * nt + e];
                job->slot_energy[e] = train_group(1, &w->local, job->codes, job->labels, &id, w);
            }
            w->out = w->grad;
            batch_no++;
            barrier_wait(&job->barrier, &sense);

            /* 2. add the threads' sums in a fixed order; SGD on this slice:
             *    weight -= lr * gradient / (n * STEPS), gradient = -sum e * lambda */
            const float scale = (float)(n * STEPS);
            const float *src[2 * MAX_THREADS];
            const int nsrc = nt + shared;
            for (int k = 0; k < nt; k++) src[k] = job->work[k]->grad;
            for (int e = 0; e < shared; e++) src[nt + e] = job->slots + (size_t)e * SLOT;
            for (int k = 0; k < nsrc; k++)        /* ask for every line at once */
                for (int i = lo; i < hi; i += 16) __builtin_prefetch(src[k] + i);
            int i = lo;
            for (; i + 4 <= hi; i += 4) {
                v4 s = ld4(src[0] + i);
                for (int k = 1; k < nsrc; k++) s += ld4(src[k] + i);
                st4(m->p + i, ld4(m->p + i) - LEARNING_RATE * (-s / scale));
            }
            for (; i < hi; i++) {
                float s = src[0][i];
                for (int k = 1; k < nsrc; k++) s += src[k][i];
                m->p[i] -= LEARNING_RATE * (-s / scale);
            }
            /* keep W1^T in step with the W1 entries of this slice */
            for (int i = lo > P_W1 ? lo : P_W1; i < hi && i < P_B1; i++) {
                const int j = (i - P_W1) / NO, o = (i - P_W1) % NO;
                m->w1t[o][j] = m->p[i];
            }
            if (tid == 0) {
                double e = 0.0;
                for (int k = 0; k < nt; k++) e += job->work[k]->energy;
                for (int k = 0; k < shared; k++) e += job->slot_energy[k];
                job->last_energy = e / (double)(n * STEPS);
            }
            barrier_wait(&job->barrier, &sense);
        }
    }

    /* free inference with the final weights */
    for (int k = tid; k < job->n_eval; k += nt)
        spike_counts(m, &job->eval_codes[k], w->wg, job->eval_counts[k]);
    return NULL;
}

static int thread_count(Job *job)
{
    cpu_set_t set;
    int cpus[1024], n = 0;
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int c = 0; c < CPU_SETSIZE && n < 1024; c++)
            if (CPU_ISSET(c, &set)) cpus[n++] = c;
    }
    if (n == 0) { n = (int)sysconf(_SC_NPROCESSORS_ONLN); for (int c = 0; c < n && c < 1024; c++) cpus[c] = c; }
    int want = n < PCSNN_MAX_THREADS ? n : PCSNN_MAX_THREADS;  /* past ~8 the batch sync dominates */
    const char *env = getenv("PCSNN_THREADS");
    if (env && atoi(env) > 0) want = atoi(env);
    if (want > MAX_THREADS) want = MAX_THREADS;
    if (want > BATCH) want = BATCH;
    if (want < 1) want = 1;
    const int pin = PCSNN_PIN && !(getenv("PCSNN_NOPIN") && atoi(getenv("PCSNN_NOPIN")));
    for (int t = 0; t < want; t++) job->cpus[t] = (pin && want <= n) ? cpus[t] : -1;
    return want;
}

static void run_job(Job *job)
{
    const int nt = thread_count(job);
    job->nthreads = nt;
    job->barrier.n = nt;
    atomic_init(&job->barrier.count, 0);
    atomic_init(&job->barrier.sense, 0);
    atomic_init(&job->barrier.sleepers, 0);
    /* One page-aligned pool with at least 64 KiB between the threads' buffers:
     * packed back to back, the eligibility phase of every thread but the
     * first ran up to 2x slower (measured; the gap removes it). */
    const size_t stride = (sizeof(Work) + 65536 + 4095) & ~(size_t)4095;
    char *pool = aligned_alloc(4096, stride * nt);
    if (!pool) { fprintf(stderr, "out of memory\n"); exit(1); }
    Work *works[MAX_THREADS];
    for (int t = 0; t < nt; t++) works[t] = (Work *)(pool + stride * t);
    job->work = works;
    job->slots = aligned_alloc(4096, (size_t)SLOT * sizeof(float) * nt);
    const int batches = job->epochs * ((job->count + BATCH - 1) / BATCH);
    job->claims = calloc((size_t)batches, sizeof(atomic_int));
    if (!job->slots || !job->claims) { fprintf(stderr, "out of memory\n"); exit(1); }
    for (int k = 0; k < NO; k++)
        for (int j = 0; j < NH; j++) job->model->w1t[k][j] = W1(job->model, j)[k];
    pthread_t threads[MAX_THREADS];
    ThreadArg args[MAX_THREADS];
    for (int t = 0; t < nt; t++) args[t] = (ThreadArg){job, t};
    for (int t = 1; t < nt; t++)
        if (pthread_create(&threads[t], NULL, job_thread, &args[t]) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            exit(1);
        }
    job_thread(&args[0]);
    for (int t = 1; t < nt; t++) pthread_join(threads[t], NULL);
    free(pool);
    free(job->slots);
    free(job->claims);
}

/* ------------------------------------------------------------------ */
/* .npz input and output (numpy's stored zip of .npy files)            */

typedef struct {
    char name[64];
    char kind;               /* 'f', 'i', 'u' or 'b' */
    int size;                /* bytes per item */
    int ndim;
    long shape[8];
    long count;
    const unsigned char *data;
} Array;

typedef struct { unsigned char *buf; int n; Array arr[64]; } Npz;

static uint32_t rd16(const unsigned char *p) { return p[0] | (uint32_t)p[1] << 8; }
static uint32_t rd32(const unsigned char *p) { return rd16(p) | rd16(p + 2) << 16; }
static uint64_t rd64(const unsigned char *p) { return rd32(p) | (uint64_t)rd32(p + 4) << 32; }

static void die(const char *msg, const char *what)
{
    fprintf(stderr, "error: %s %s\n", msg, what ? what : "");
    exit(1);
}

static void parse_npy(Array *a, const unsigned char *p, uint64_t len)
{
    if (len < 10 || memcmp(p, "\x93NUMPY", 6) != 0) die("not an .npy member:", a->name);
    uint32_t hlen, off;
    if (p[6] == 1) { hlen = rd16(p + 8); off = 10; } else { hlen = rd32(p + 8); off = 12; }
    char header[1024];
    if (hlen >= sizeof header) die("npy header too long:", a->name);
    memcpy(header, p + off, hlen);
    header[hlen] = 0;
    const char *d = strstr(header, "'descr':");
    const char *s = strstr(header, "'shape':");
    if (!d || !s || strstr(header, "'fortran_order': True")) die("unsupported npy header:", a->name);
    d = strchr(d + 8, '\'');
    if (!d) die("bad descr:", a->name);
    if (d[1] != '<' && d[1] != '|' && d[1] != '=') die("big-endian array:", a->name);
    a->kind = d[2];
    a->size = atoi(d + 3);
    s = strchr(s, '(');
    a->ndim = 0;
    a->count = 1;
    for (s++; *s && *s != ')';) {
        if (*s >= '0' && *s <= '9') {
            long v = strtol(s, (char **)&s, 10);
            a->shape[a->ndim++] = v;
            a->count *= v;
        } else s++;
    }
    a->data = p + off + hlen;
    if ((uint64_t)(off + hlen) + (uint64_t)a->count * a->size > len) die("truncated array:", a->name);
}

static void npz_read(const char *path, Npz *z)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    z->buf = malloc(size + 1);
    if (!z->buf || fread(z->buf, 1, size, f) != (size_t)size) die("cannot read", path);
    fclose(f);
    z->n = 0;
    long pos = 0;
    while (pos + 30 <= size && rd32(z->buf + pos) == 0x04034b50) {
        const unsigned char *h = z->buf + pos;
        if (rd16(h + 8) != 0) die("compressed .npz is not supported:", path);
        uint64_t csize = rd32(h + 18);
        uint32_t nlen = rd16(h + 26), xlen = rd16(h + 28);
        const unsigned char *extra = h + 30 + nlen;
        if (csize == 0xFFFFFFFFu) {          /* zip64: sizes live in the extra field */
            for (uint32_t e = 0; e + 4 <= xlen;) {
                uint32_t id = rd16(extra + e), sz = rd16(extra + e + 2);
                if (id == 1) {
                    uint64_t usize = rd64(extra + e + 4);
                    csize = sz >= 16 ? rd64(extra + e + 12) : usize;
                    break;
                }
                e += 4 + sz;
            }
        }
        if (rd16(h + 6) & 8) die("zip data descriptors are not supported:", path);
        if (z->n == 64) die("too many arrays in", path);
        Array *a = &z->arr[z->n++];
        uint32_t keep = nlen < 63 ? nlen : 63;
        memcpy(a->name, h + 30, keep);
        a->name[keep] = 0;
        char *dot = strrchr(a->name, '.');
        if (dot && strcmp(dot, ".npy") == 0) *dot = 0;
        const unsigned char *data = extra + xlen;
        parse_npy(a, data, csize);
        pos = (data - z->buf) + (long)csize;
    }
}

static const Array *npz_get(const Npz *z, const char *name)
{
    for (int i = 0; i < z->n; i++)
        if (strcmp(z->arr[i].name, name) == 0) return &z->arr[i];
    die("missing array", name);
    return NULL;
}

static double item_f64(const Array *a, long i)
{
    const unsigned char *p = a->data + i * a->size;
    if (a->kind == 'f' && a->size == 8) { double v; memcpy(&v, p, 8); return v; }
    if (a->kind == 'f' && a->size == 4) { float v; memcpy(&v, p, 4); return v; }
    if (a->kind == 'i' && a->size == 8) { int64_t v; memcpy(&v, p, 8); return (double)v; }
    if (a->kind == 'i' && a->size == 4) { int32_t v; memcpy(&v, p, 4); return v; }
    if ((a->kind == 'b' || a->kind == 'u') && a->size == 1) return p[0];
    die("unsupported dtype for", a->name);
    return 0;
}

static double *as_f64(const Array *a)
{
    double *out = malloc((a->count ? a->count : 1) * sizeof *out);
    if (a->kind == 'f' && a->size == 8) memcpy(out, a->data, a->count * 8);
    else for (long i = 0; i < a->count; i++) out[i] = item_f64(a, i);
    return out;
}

static int *as_int(const Array *a)
{
    int *out = malloc((a->count ? a->count : 1) * sizeof *out);
    for (long i = 0; i < a->count; i++) out[i] = (int)item_f64(a, i);
    return out;
}

/* output arrays are written as little-endian float64 ('f') or int64 ('i') */
typedef struct { const char *name; char kind; int ndim; long shape[3]; const double *values; } Out;

static uint32_t crc_table[256];

static uint32_t crc32_of(const unsigned char *p, size_t n)
{
    if (!crc_table[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = crc_table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void put16(unsigned char *p, uint32_t v) { p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; }
static void put32(unsigned char *p, uint32_t v) { put16(p, v & 0xFFFF); put16(p + 2, v >> 16); }

static void npz_write(const char *path, const Out *arrays, int n)
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    uint32_t offsets[64], crcs[64], sizes[64];
    unsigned char *blobs[64];
    uint32_t pos = 0;
    for (int a = 0; a < n; a++) {
        const Out *o = &arrays[a];
        long count = 1;
        char shape[128] = "";
        for (int d = 0; d < o->ndim; d++) {
            count *= o->shape[d];
            char part[32];
            snprintf(part, sizeof part, o->ndim == 1 ? "%ld," : (d ? " %ld" : "%ld"), o->shape[d]);
            if (o->ndim > 1 && d < o->ndim - 1) strcat(part, ",");
            strcat(shape, part);
        }
        char header[256];
        int hl = snprintf(header, sizeof header, "{'descr': '<%c8', 'fortran_order': False, 'shape': (%s), }",
                          o->kind, shape);
        int total = 10 + hl + 1;
        int padded = (total + 63) / 64 * 64;
        int hlen = padded - 10;
        size_t size = (size_t)padded + count * 8;
        unsigned char *b = malloc(size);
        memcpy(b, "\x93NUMPY\x01\x00", 8);
        put16(b + 8, (uint32_t)hlen);
        memcpy(b + 10, header, hl);
        memset(b + 10 + hl, ' ', hlen - hl - 1);
        b[padded - 1] = '\n';
        for (long i = 0; i < count; i++) {
            if (o->kind == 'f') memcpy(b + padded + i * 8, &o->values[i], 8);
            else { int64_t v = (int64_t)o->values[i]; memcpy(b + padded + i * 8, &v, 8); }
        }
        char name[80];
        snprintf(name, sizeof name, "%s.npy", o->name);
        uint32_t nlen = (uint32_t)strlen(name);
        unsigned char lh[30] = {0};
        put32(lh, 0x04034b50);
        put16(lh + 4, 20);
        put16(lh + 12, 33);                  /* 1980-01-01 */
        crcs[a] = crc32_of(b, size);
        sizes[a] = (uint32_t)size;
        put32(lh + 14, crcs[a]);
        put32(lh + 18, sizes[a]);
        put32(lh + 22, sizes[a]);
        put16(lh + 26, nlen);
        fwrite(lh, 1, 30, f);
        fwrite(name, 1, nlen, f);
        fwrite(b, 1, size, f);
        offsets[a] = pos;
        pos += 30 + nlen + (uint32_t)size;
        blobs[a] = b;
    }
    uint32_t cd_start = pos, cd_size = 0;
    for (int a = 0; a < n; a++) {
        char name[80];
        snprintf(name, sizeof name, "%s.npy", arrays[a].name);
        uint32_t nlen = (uint32_t)strlen(name);
        unsigned char ch[46] = {0};
        put32(ch, 0x02014b50);
        put16(ch + 4, 20);
        put16(ch + 6, 20);
        put16(ch + 14, 33);
        put32(ch + 16, crcs[a]);
        put32(ch + 20, sizes[a]);
        put32(ch + 24, sizes[a]);
        put16(ch + 28, nlen);
        put32(ch + 42, offsets[a]);
        fwrite(ch, 1, 46, f);
        fwrite(name, 1, nlen, f);
        cd_size += 46 + nlen;
        free(blobs[a]);
    }
    unsigned char end[22] = {0};
    put32(end, 0x06054b50);
    put16(end + 8, (uint32_t)n);
    put16(end + 10, (uint32_t)n);
    put32(end + 12, cd_size);
    put32(end + 16, cd_start);
    fwrite(end, 1, 22, f);
    if (fclose(f) != 0) die("cannot finish", path);
}

/* ------------------------------------------------------------------ */
/* Model I/O                                                            */

static void load_model(Model *m, const Npz *z, const char *prefix)
{
    char name[64];
    snprintf(name, sizeof name, "%sweight_0", prefix);
    const Array *w0 = npz_get(z, name);
    snprintf(name, sizeof name, "%sbias_0", prefix);
    const Array *b0 = npz_get(z, name);
    snprintf(name, sizeof name, "%sweight_1", prefix);
    const Array *w1 = npz_get(z, name);
    snprintf(name, sizeof name, "%sbias_1", prefix);
    const Array *b1 = npz_get(z, name);
    if (w0->ndim != 2 || w1->ndim != 2 || w0->shape[1] != w1->shape[0])
        die("bad weight shapes", NULL);
    m->ni = (int)w0->shape[0];
    m->nh = (int)w0->shape[1];
    m->no = (int)w1->shape[1];
    if (m->ni > NI || m->nh > NH || m->no > NO || b0->count != m->nh || b1->count != m->no)
        die("network larger than compiled widths (64-32-12) or bad bias shape", NULL);
    memset(m->p, 0, sizeof m->p);
    for (int i = 0; i < m->ni; i++)
        for (int j = 0; j < m->nh; j++) W0(m, i)[j] = (float)item_f64(w0, (long)i * m->nh + j);
    for (int j = 0; j < m->nh; j++) B0(m)[j] = (float)item_f64(b0, j);
    for (int j = 0; j < m->nh; j++)
        for (int o = 0; o < m->no; o++) W1(m, j)[o] = (float)item_f64(w1, (long)j * m->no + o);
    for (int o = 0; o < m->no; o++) B1(m)[o] = (float)item_f64(b1, o);
}

/* weight_0, bias_0, weight_1, bias_1 as float64 output arrays (prefix added) */
static void model_outputs(const Model *m, const char *prefix, Out *out, double *store, char names[4][64])
{
    double *w0 = store, *b0 = w0 + m->ni * m->nh, *w1 = b0 + m->nh, *b1 = w1 + m->nh * m->no;
    for (int i = 0; i < m->ni; i++)
        for (int j = 0; j < m->nh; j++) w0[i * m->nh + j] = W0(m, i)[j];
    for (int j = 0; j < m->nh; j++) b0[j] = B0(m)[j];
    for (int j = 0; j < m->nh; j++)
        for (int o = 0; o < m->no; o++) w1[j * m->no + o] = W1(m, j)[o];
    for (int o = 0; o < m->no; o++) b1[o] = B1(m)[o];
    snprintf(names[0], 64, "%sweight_0", prefix);
    snprintf(names[1], 64, "%sbias_0", prefix);
    snprintf(names[2], 64, "%sweight_1", prefix);
    snprintf(names[3], 64, "%sbias_1", prefix);
    out[0] = (Out){names[0], 'f', 2, {m->ni, m->nh}, w0};
    out[1] = (Out){names[1], 'f', 1, {m->nh}, b0};
    out[2] = (Out){names[2], 'f', 2, {m->nh, m->no}, w1};
    out[3] = (Out){names[3], 'f', 1, {m->no}, b1};
}

/* ------------------------------------------------------------------ */
/* Commands                                                             */

static int run(const char *src, const char *dst)
{
    Npz z;
    npz_read(src, &z);
    static Model model;
    load_model(&model, &z, "");
    const Array *xt = npz_get(&z, "x_train"), *yt = npz_get(&z, "y_train");
    const Array *xv = npz_get(&z, "x_val"), *eo = npz_get(&z, "epoch_order");
    const int ni = model.ni;
    if (xt->ndim != 2 || xt->shape[1] != ni || xv->ndim != 2 || xv->shape[1] != ni || eo->ndim != 2)
        die("bad input shapes", NULL);
    Job job = {0};
    job.model = &model;
    job.n_train = (int)xt->shape[0];
    job.x_train = as_f64(xt);
    job.labels = as_int(yt);
    job.order = as_int(eo);
    job.epochs = (int)eo->shape[0];
    job.count = (int)eo->shape[1];
    for (long i = 0; i < eo->count; i++)
        if (job.order[i] < 0 || job.order[i] >= job.n_train) die("epoch_order index out of range", NULL);
    for (int k = 0; k < job.n_train; k++)
        if (job.labels[k] < 0 || job.labels[k] >= model.no) die("label out of range", NULL);
    job.n_eval = (int)xv->shape[0];
    job.x_eval = as_f64(xv);
    job.codes = malloc(job.n_train * sizeof(Code));
    job.eval_codes = malloc(job.n_eval * sizeof(Code));
    job.eval_counts = malloc(job.n_eval * sizeof *job.eval_counts);
    run_job(&job);

    for (int i = 0; i < P_SIZE; i++)
        if (!isfinite(model.p[i])) die("non-finite final weights", NULL);
    double *pred = malloc(job.n_eval * sizeof *pred);
    for (int k = 0; k < job.n_eval; k++) pred[k] = argmax_counts(job.eval_counts[k], model.no);
    static double store[P_SIZE];
    char names[4][64];
    Out out[5];
    model_outputs(&model, "", out, store, names);
    out[4] = (Out){"predictions", 'i', 1, {job.n_eval}, pred};
    npz_write(dst, out, 5);
    return 0;
}

static int check(const char *src, const char *dst)
{
    Npz z;
    npz_read(src, &z);

    /* Case 1: four steps of one IF pair and one eligibility trace, from zero state. */
    const Array *pre = npz_get(&z, "pre"), *err = npz_get(&z, "error"), *chg = npz_get(&z, "charge");
    const int steps = (int)chg->shape[0], width = (int)chg->shape[1], npre = (int)pre->shape[1];
    if (steps > STEPS || width > NH || npre > NI) die("check case too large", NULL);
    float u[STEPS][NH] = {{0}}, e[STEPS][NH] = {{0}}, fired[STEPS][NH] = {{0}}, volt[STEPS][NH] = {{0}};
    v4 vv[HV];
    for (int v = 0; v < HV; v++) vv[v] = splat(0.0f);
    for (int t = 0; t < steps; t++) {
        float q[NH] = {0};
        for (int j = 0; j < width; j++) {
            q[j] = (float)item_f64(chg, t * width + j);
            e[t][j] = (float)item_f64(err, t * width + j);
        }
        for (int v = 0; v < HV; v++) {
            v4 uu;
            vi4 m;
            st4(fired[t] + 4 * v, if_step(&vv[v], ld4(q + 4 * v), &uu, &m));
            st4(u[t] + 4 * v, uu);
            st4(volt[t] + 4 * v, vv[v]);
        }
    }
    double *spikes = calloc(steps * width, sizeof(double)), *voltage = calloc(steps * width, sizeof(double));
    for (int t = 0; t < steps; t++)
        for (int j = 0; j < width; j++) {
            spikes[t * width + j] = fired[t][j];
            voltage[t * width + j] = volt[t][j];
        }
    uint8_t t0[NI + 1];
    uint32_t bits[NI + 1];
    for (int i = 0; i < npre; i++) {
        bits[i] = 0;
        for (int t = 0; t < steps; t++) bits[i] |= (uint32_t)(item_f64(pre, t * npre + i) != 0.0) << t;
        t0[i] = 0;
    }
    t0[npre] = 0;
    bits[npre] = ~0u;                         /* the bias input is always 1 */
    int cols[NH];
    for (int j = 0; j < width; j++) cols[j] = j;
    Work *w = aligned_alloc(64, (sizeof(Work) + 63) & ~(size_t)63);
    memset(w, 0, sizeof *w);
    float *rec = calloc((size_t)(npre + 1) * STEPS * NH, sizeof(float));
    eligibility(steps, width, cols, 1, &u[0][0], &e[0][0], NH, npre + 1, t0, bits, w, rec);
    double *elig = calloc((size_t)steps * (npre + 1) * width, sizeof(double));
    double *gsum = calloc((size_t)(npre + 1) * width, sizeof(double));
    for (int r = 0; r <= npre; r++)
        for (int j = 0; j < width; j++) {
            gsum[r * width + j] = -w->acc[r][j];   /* gradient sum = sum of -e * lambda */
            for (int t = 0; t < steps; t++)
                elig[(t * (npre + 1) + r) * width + j] = rec[(r * STEPS + t) * NH + j];
        }

    /* Case 2: one SGD step of the small network on three samples, then free inference. */
    static Model model;
    load_model(&model, &z, "");
    const Array *sx = npz_get(&z, "small_x"), *sy = npz_get(&z, "small_y");
    const int n = (int)sx->shape[0];
    Job job = {0};
    job.model = &model;
    job.n_train = n;
    job.x_train = as_f64(sx);
    job.labels = as_int(sy);
    int *order = malloc(n * sizeof *order);
    for (int k = 0; k < n; k++) order[k] = k;
    job.order = order;
    job.epochs = 1;
    job.count = n;
    job.n_eval = n;
    job.x_eval = job.x_train;
    job.codes = malloc(n * sizeof(Code));
    job.eval_codes = malloc(n * sizeof(Code));
    job.eval_counts = malloc(n * sizeof *job.eval_counts);
    run_job(&job);
    double *counts = malloc((size_t)n * model.no * sizeof *counts);
    for (int k = 0; k < n; k++)
        for (int o = 0; o < model.no; o++) counts[k * model.no + o] = job.eval_counts[k][o];
    double energy = job.last_energy;

    static double store[P_SIZE];
    char names[4][64];
    Out out[10];
    out[0] = (Out){"spikes", 'i', 2, {steps, width}, spikes};
    out[1] = (Out){"voltage", 'f', 2, {steps, width}, voltage};
    out[2] = (Out){"eligibility", 'f', 3, {steps, npre + 1, width}, elig};
    out[3] = (Out){"gradient_sum", 'f', 2, {npre + 1, width}, gsum};
    out[4] = (Out){"small_energy", 'f', 0, {0}, &energy};
    out[5] = (Out){"small_counts", 'i', 2, {n, model.no}, counts};
    model_outputs(&model, "updated_", out + 6, store, names);
    npz_write(dst, out, 10);
    return 0;
}

int main(int argc, char **argv)
{
    init_tables();
    ALPHA = (float)(1.0 - exp(-0.5));
    DECAY = 1.0f - ALPHA;
    for (int t = 0; t < STEPS; t++) {
        decay_pow[t] = (float)pow((double)DECAY, t);
        decay_inv[t] = (float)pow((double)DECAY, -t);
    }
    if (argc == 4 && strcmp(argv[1], "run") == 0) return run(argv[2], argv[3]);
    if (argc == 4 && strcmp(argv[1], "check") == 0) return check(argv[2], argv[3]);
    fprintf(stderr, "usage: pcsnn run INPUTS.npz RESULT.npz | pcsnn check CHECK.npz OUT.npz\n");
    return 2;
}
