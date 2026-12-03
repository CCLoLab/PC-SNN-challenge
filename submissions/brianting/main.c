/*
 * Causal PC-SNN contest submission in C (float32, 4-wide SIMD, pthreads).
 *
 *   pcsnn run   <inputs.npz> <result.txt>     100 epochs, then free inference on x_val
 *   pcsnn check <check.npz>  <check_out.txt>  the two small cases from check.npz
 *
 * The model and every formula are the ones in causal_pc.py / docs/causal_pc_math.md.
 * What changes is the order of the work (README.md explains each point):
 *
 *  1. Gradients backwards in time. Each synapse's eligibility obeys
 *       a(t)  = v(t-1) + pre(t)          (charge in)
 *       s(t)  = g(t) a(t)                (surrogate spike sensitivity)
 *       v(t)  = (1 - g(t)) a(t)          (soft reset)
 *       tr(t) = (1-alpha) tr(t-1) + alpha s(t)
 *     and the layer gradient is -sum_t e(t) tr(t). Every coefficient depends only
 *     on the postsynaptic neuron, so the same sum is
 *       sum_t e(t) tr(t) = sum_t pre(t) rho(t),
 *       mu(t)  = e(t) + (1-alpha) mu(t+1)
 *       rho(t) = alpha g(t) mu(t) + (1 - g(t)) rho(t+1),     mu(T) = rho(T) = 0
 *     i.e. one backward pass per neuron instead of a trace per synapse.
 *  2. Spikes are 0/1, so "spikes @ W" is a sum of a few rows of W, and the
 *     gradient sum_t pre(t) rho(t) adds rho to the rows of the inputs that fired.
 *  3. Input spike trains depend only on the pixels: computed once per run.
 *     Inputs with the same 32-step spike train (the same pixel value) always
 *     fire together, so they are added as one group (see Code).
 *  4. Samples in a batch are independent: threads claim them one at a time,
 *     then claim slices of the SGD step (see Trainer). No thread waits for a
 *     particular other thread, so a thread that loses its core stalls nobody.
 *  5. float32 in 4-lane vectors (GCC/Clang vector extensions, NEON on the
 *     Orin). Layers are padded to fixed sizes 64 -> 32 -> 12: padded neurons
 *     have zero weights, never fire, carry zero error and get zero gradient, so
 *     the 3-2-2 network of check.npz runs through exactly the same kernel.
 *  6. Terms that are exactly zero are skipped: output classes with zero error
 *     add nothing to the feedback message, and the PC energy (read only by the
 *     check) is computed only for the last batch.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <limits.h>
#include <time.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define T 32              /* time steps per sample */
#define TEACHER_EVERY 4   /* teacher spikes at t = 3, 7, ..., 31 */
#define NI 64             /* input slots (one uint64 spike mask per step) */
#define NH 32             /* hidden slots (one uint32 spike mask per step) */
#define NO 12             /* output slots: 10 classes padded to 3 vectors */
#define HV (NH / 4)
#define OV (NO / 4)
#define NCLASS 10         /* at most 10 classes (the label must fit the padded output) */
#define BATCH 64
#define MAXTHREADS 16

typedef float v4 __attribute__((vector_size(16)));
typedef int32_t v4i __attribute__((vector_size(16)));

/* Parameters (and gradients) in one block. Row i of w0 belongs to input i,
 * row NI is the bias; same for w1 with hidden rows and bias row NH. */
typedef struct {
    v4 w0[NI + 1][HV];
    v4 w1[NH + 1][OV];
} Params;
#define NPARAM ((int)(sizeof(Params) / sizeof(float)))

static float ALPHA;   /* 1 - exp(-1/2), set in main */

static void die(const char *msg) { fprintf(stderr, "pcsnn: %s\n", msg); exit(1); }

/* ------------------------------------------------------------------ vector helpers */

static inline v4 splat(float x) { return (v4){x, x, x, x}; }
static inline v4 vsel(v4i m, v4 a, v4 b) { return (v4)((m & (v4i)a) | (~m & (v4i)b)); }
static inline v4 vabs(v4 x) { return (v4)((v4i)x & (v4i){0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff}); }
static inline uint32_t hor(v4i x) { return (uint32_t)(x[0] | x[1] | x[2] | x[3]); }

/* d(spike)/d(voltage) stand-in at the pre-reset voltage u:
 * 0.5 / (1 + |u - 1| / 0.5)^2 = 0.125 / (|u - 1| + 0.5)^2, one operation fewer. */
static inline v4 surrogate(v4 u) {
    v4 d = vabs(u - splat(1.0f)) + splat(0.5f);
#if defined(FAST_RECIP) && defined(__aarch64__)
    float32x4_t x = (float32x4_t)(d * d), r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return splat(0.125f) * (v4)r;
#else
    return splat(0.125f) / (d * d);
#endif
}

/* Bit weights that turn a lane-wise -1/0 compare into a spike bitmask. */
static const v4i BIT[HV] = {
    {1 << 0, 1 << 1, 1 << 2, 1 << 3},     {1 << 4, 1 << 5, 1 << 6, 1 << 7},
    {1 << 8, 1 << 9, 1 << 10, 1 << 11},   {1 << 12, 1 << 13, 1 << 14, 1 << 15},
    {1 << 16, 1 << 17, 1 << 18, 1 << 19}, {1 << 20, 1 << 21, 1 << 22, 1 << 23},
    {1 << 24, 1 << 25, 1 << 26, 1 << 27}, {1 << 28, 1 << 29, 1 << 30, (int32_t)(1u << 31)},
};

/* Spikes are 0/1, so spikes @ W is a sum of rows: acc += rows of W picked by mask. */
#define SUM_ROWS(acc, W, mask, NV)                                          \
    do {                                                                    \
        uint64_t m_ = (mask);                                               \
        while (m_) {                                                        \
            int i_ = __builtin_ctzll(m_);                                   \
            m_ &= m_ - 1;                                                   \
            for (int q_ = 0; q_ < NV; q_++) acc[q_] += W[i_][q_];           \
        }                                                                   \
    } while (0)

/* The transpose: rows of G picked by mask += r. */
#define ADD_TO_ROWS(G, mask, r, NV)                                         \
    do {                                                                    \
        uint64_t m_ = (mask);                                               \
        while (m_) {                                                        \
            int i_ = __builtin_ctzll(m_);                                   \
            m_ &= m_ - 1;                                                   \
            for (int q_ = 0; q_ < NV; q_++) G[i_][q_] += r[q_];             \
        }                                                                   \
    } while (0)

#define VSET(x, v, NV) do { for (int q_ = 0; q_ < NV; q_++) x[q_] = (v); } while (0)
#define VADD(x, y, NV) do { for (int q_ = 0; q_ < NV; q_++) x[q_] += y[q_]; } while (0)

/* One backward (adjoint) step for NV vectors of neurons; see the top comment. */
#define ADJOINT(mu, rho, e, g, NV)                                          \
    do {                                                                    \
        const v4 a_ = splat(ALPHA), keep_ = splat(1.0f - ALPHA);            \
        for (int q_ = 0; q_ < NV; q_++) {                                   \
            mu[q_] = e[q_] + keep_ * mu[q_];                                \
            /* = a g mu + (1 - g) rho, in two operations */                 \
            rho[q_] += g[q_] * (a_ * mu[q_] - rho[q_]);                     \
        }                                                                   \
    } while (0)

/* ------------------------------------------------------------------ npz reading */
/* np.savez writes an uncompressed zip of .npy files, so each array is a plain
 * little-endian block inside the file: read the file once and point into it. */

typedef struct { char name[48]; const unsigned char *data; char kind; int size; long count; } Arr;
typedef struct { unsigned char *buf; Arr arr[32]; int n; } Npz;

static unsigned rd16(const unsigned char *p) { return p[0] | p[1] << 8; }
static uint32_t rd32(const unsigned char *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static void npz_load(Npz *z, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open npz");
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    z->buf = malloc(len);
    if (fread(z->buf, 1, len, f) != (size_t)len) die("short read");
    fclose(f);
    z->n = 0;
    const unsigned char *p = z->buf, *end = z->buf + len;
    while (p + 30 <= end && rd32(p) == 0x04034b50 && z->n < 32) {
        if (rd16(p + 8) != 0) die("compressed npz is not supported");
        uint64_t size = rd32(p + 22);
        unsigned nlen = rd16(p + 26), xlen = rd16(p + 28);
        const unsigned char *name = p + 30, *npy = name + nlen + xlen;
        if (size == 0xffffffffu) {  /* np.savez forces zip64: the real size is in the extra field */
            const unsigned char *x = name + nlen, *xend = x + xlen;
            size = 0;
            while (x + 4 <= xend) {
                unsigned id = rd16(x), l = rd16(x + 2);
                if (id == 1 && l >= 8) { size = rd32(x + 4) | (uint64_t)rd32(x + 8) << 32; break; }
                x += 4 + l;
            }
            if (!size) die("bad zip64 extra field");
        }
        Arr *a = &z->arr[z->n++];
        unsigned k = nlen - 4 < sizeof a->name - 1 ? nlen - 4 : sizeof a->name - 1; /* drop ".npy" */
        memcpy(a->name, name, k);
        a->name[k] = 0;
        unsigned hlen, hstart;
        if (npy[6] == 1) { hlen = rd16(npy + 8); hstart = 10; }
        else { hlen = rd32(npy + 8); hstart = 12; }
        const char *d = strstr((const char *)npy + hstart, "descr");
        if (!d) die("bad npy header");
        d = strchr(d + 6, '\'') + 1;  /* e.g. <f8, <i8, |b1 */
        a->kind = d[1];
        a->size = d[2] - '0';
        a->data = npy + hstart + hlen;
        a->count = (long)(size - hstart - hlen) / a->size;
        p = npy + size;
    }
}

static const Arr *npz_get(const Npz *z, const char *name) {
    for (int i = 0; i < z->n; i++)
        if (!strcmp(z->arr[i].name, name)) return &z->arr[i];
    fprintf(stderr, "pcsnn: missing array %s\n", name);
    exit(1);
}

static double *get_f64(const Npz *z, const char *name, long *count) {
    const Arr *a = npz_get(z, name);
    double *out = malloc(sizeof(double) * (a->count ? a->count : 1));
    if (a->kind == 'f' && a->size == 8) memcpy(out, a->data, 8 * a->count);
    else if (a->kind == 'i' && a->size == 8)
        for (long i = 0; i < a->count; i++) { int64_t v; memcpy(&v, a->data + 8 * i, 8); out[i] = (double)v; }
    else die("unexpected dtype");
    if (count) *count = a->count;
    return out;
}

static int64_t *get_i64(const Npz *z, const char *name, long *count) {
    const Arr *a = npz_get(z, name);
    if (a->kind != 'i' || a->size != 8) die("expected int64");
    int64_t *out = malloc(8 * a->count);
    memcpy(out, a->data, 8 * a->count);
    if (count) *count = a->count;
    return out;
}

/* ------------------------------------------------------------------ text output */

static void put_header(FILE *f, const char *name, int nd, const long *dims) {
    fputs(name, f);
    for (int i = 0; i < nd; i++) fprintf(f, " %ld", dims[i]);
    fputc('\n', f);
}

static void put_f(FILE *f, const char *name, int nd, const long *dims, const double *v) {
    put_header(f, name, nd, dims);
    long n = 1, row = nd ? dims[nd - 1] : 1;
    for (int i = 0; i < nd; i++) n *= dims[i];
    for (long i = 0; i < n; i++) fprintf(f, "%.17g%c", v[i], (i + 1) % row ? ' ' : '\n');
}

static void put_i(FILE *f, const char *name, int nd, const long *dims, const long *v) {
    put_header(f, name, nd, dims);
    long n = 1, row = dims[nd - 1];
    for (int i = 0; i < nd; i++) n *= dims[i];
    for (long i = 0; i < n; i++) fprintf(f, "%ld%c", v[i], (i + 1) % row ? ' ' : '\n');
}

/* ------------------------------------------------------------------ the model */

typedef struct { int ni, nh, no; Params *p; } Net;   /* real sizes; storage is padded */

/* aligned_alloc needs a size that is a multiple of the alignment. */
static Params *new_params(void) {
    Params *p = aligned_alloc(128, (sizeof(Params) + 127) / 128 * 128);
    if (!p) die("out of memory");
    return p;
}

/* Input IF encoder, in float64 like the reference: one bit per input per step. */
static void encode(const double *x, int ni, uint64_t *mask) {
    double v[NI] = {0};
    for (int t = 0; t < T; t++) {
        uint64_t m = 0;
        for (int i = 0; i < ni; i++) {
            double u = v[i] + 0.5 * x[i];
            int s = u >= 1.0;
            v[i] = u - (double)s;
            m |= (uint64_t)s << i;
        }
        mask[t] = m;
    }
}

/* A training sample, coded once per run. Inputs with identical 32-step spike
 * trains (in the digits: the same pixel value) form one group, because they
 * always fire together: group g holds the inputs in members[g] and fires at
 * step t when bit g of active[t] is set. Inputs that never fire are dropped. */
typedef struct {
    uint64_t active[T];
    int ng;
    uint64_t members[NI];
} Code;

static void code_sample(const double *x, int ni, Code *c) {
    uint64_t mask[T];
    uint32_t train[NI] = {0};
    encode(x, ni, mask);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < ni; i++) train[i] |= (uint32_t)(mask[t] >> i & 1) << t;
    c->ng = 0;
    for (int t = 0; t < T; t++) c->active[t] = 0;
    for (int i = 0; i < ni; i++) {
        if (!train[i]) continue;
        int g = 0;
        while (g < c->ng && train[__builtin_ctzll(c->members[g])] != train[i]) g++;
        if (g == c->ng) {
            c->members[c->ng++] = 0;
            for (int t = 0; t < T; t++) c->active[t] |= (uint64_t)(train[i] >> t & 1) << g;
        }
        c->members[g] |= 1ull << i;
    }
}

/* Train on one sample: 32 steps forward, then the backward gradient pass.
 * Adds sum_t e*tr (the negative of the reference's gradient) into G, and the
 * sample's PC energy into *energy when want_energy is set (only check.npz
 * reads it, so full training computes it only for the last batch). w1t is W1
 * transposed (no bias), for the feedback message (output error * slope) @ W1^T. */
static inline __attribute__((always_inline)) void
train_sample_impl(const Params *W, const v4 w1t[NO][HV], Params *G,
                  const Code *c, int label, double *energy, const int want_energy) {
    const v4 one = splat(1.0f), zero = splat(0.0f), a = splat(ALPHA);
    v4 vp[HV], vr[HV], he[HV], fb[HV], vo[OV], oe[OV], teacher[OV];
    v4 GP[T][HV], HE[T][HV], GO[T][OV], OE[T][OV];
    uint32_t HM[T];
    VSET(vp, zero, HV); VSET(vr, zero, HV); VSET(he, zero, HV); VSET(fb, zero, HV);
    VSET(vo, zero, OV); VSET(oe, zero, OV);
    for (int q = 0; q < OV; q++)
        for (int l = 0; l < 4; l++) teacher[q][l] = 4 * q + l == label ? 1.0f : 0.0f;
    double en = 0;

    /* Summed input weights of each group: inputs @ W0 = sum of the firing groups' U. */
    const int ng = c->ng;
    v4 U[NI][HV];
    for (int g = 0; g < ng; g++) {
        VSET(U[g], zero, HV);
        SUM_ROWS(U[g], W->w0, c->members[g], HV);
    }

    for (int t = 0; t < T; t++) {
        v4 hc[HV], oc[OV], esum = zero;
        VSET(hc, zero, HV);
        SUM_ROWS(hc, U, c->active[t], HV);
        VADD(hc, W->w0[NI], HV);                        /* + bias */
        v4i hbits = {0, 0, 0, 0};
        for (int q = 0; q < HV; q++) {
            v4 up = vp[q] + hc[q];                      /* prediction neuron */
            v4 ps = (v4)((up >= one) & (v4i)one);
            vp[q] = up - ps;
            GP[t][q] = surrogate(up);
            v4 ur = vr[q] + (hc[q] + fb[q]);            /* representation neuron */
            v4i fire = ur >= one;
            v4 hs = (v4)(fire & (v4i)one);
            vr[q] = ur - hs;
            hbits |= fire & BIT[q];
            he[q] += a * ((hs - ps) - he[q]);
            HE[t][q] = he[q];
            if (want_energy) esum += he[q] * he[q];
        }
        const uint32_t hm = hor(hbits);
        HM[t] = hm;
        VSET(oc, zero, OV);
        SUM_ROWS(oc, W->w1, hm, OV);
        VADD(oc, W->w1[NH], OV);
        const v4 target_on = t % TEACHER_EVERY == TEACHER_EVERY - 1 ? one : zero;
        v4 d[OV];
        for (int q = 0; q < OV; q++) {
            v4 uo = vo[q] + oc[q];
            v4 os = (v4)((uo >= one) & (v4i)one);
            vo[q] = uo - os;
            v4 g = surrogate(uo);
            oe[q] += a * ((teacher[q] * target_on - os) - oe[q]);
            GO[t][q] = g;
            OE[t][q] = oe[q];
            if (want_energy) esum += oe[q] * oe[q];
            d[q] = oe[q] * g;
        }
        if (want_energy) en += 0.5 * (double)(esum[0] + esum[1] + esum[2] + esum[3]);

        /* Feedback for the next step: clip(8 * d @ W1^T - 0.25 * hidden_error, +-0.5).
         * Most classes have exactly zero error (they never fired and are not the
         * target), so d_k = 0 and their terms are exactly zero: add only the others. */
        v4i dbits = {0, 0, 0, 0};
        for (int q = 0; q < OV; q++) dbits |= (d[q] != zero) & BIT[q];
        const float *dflat = (const float *)d;
        v4 m[HV];
        VSET(m, zero, HV);
        for (uint32_t live = hor(dbits); live; live &= live - 1) {
            const int k = __builtin_ctz(live);
            const v4 dk = splat(dflat[k]);
            for (int q = 0; q < HV; q++) m[q] += dk * w1t[k][q];
        }
        for (int q = 0; q < HV; q++) {
            v4 f = splat(8.0f) * m[q] - splat(0.25f) * he[q];
            f = vsel(f < splat(-0.5f), splat(-0.5f), f);
            fb[q] = vsel(f > splat(0.5f), splat(0.5f), f);
        }
    }

    /* Backward pass. Layer 0: sum_t pre(t) rho(t) is first summed per group
     * (R), then added once to every member input's row. */
    v4 mu0[HV], rho0[HV], mu1[OV], rho1[OV], R[NI][HV], rb0[HV], rb1[OV];
    VSET(mu0, zero, HV); VSET(rho0, zero, HV); VSET(rb0, zero, HV);
    VSET(mu1, zero, OV); VSET(rho1, zero, OV); VSET(rb1, zero, OV);
    for (int g = 0; g < ng; g++) VSET(R[g], zero, HV);
    for (int t = T - 1; t >= 0; t--) {
        ADJOINT(mu0, rho0, HE[t], GP[t], HV);
        ADD_TO_ROWS(R, c->active[t], rho0, HV);
        VADD(rb0, rho0, HV);
        ADJOINT(mu1, rho1, OE[t], GO[t], OV);
        ADD_TO_ROWS(G->w1, HM[t], rho1, OV);
        VADD(rb1, rho1, OV);
    }
    for (int g = 0; g < ng; g++) ADD_TO_ROWS(G->w0, c->members[g], R[g], HV);
    VADD(G->w0[NI], rb0, HV);
    VADD(G->w1[NH], rb1, OV);
    if (want_energy) *energy += en;
}

static void train_sample(const Params *W, const v4 w1t[NO][HV], Params *G, const Code *c, int label) {
    train_sample_impl(W, w1t, G, c, label, NULL, 0);
}
static void train_sample_energy(const Params *W, const v4 w1t[NO][HV], Params *G, const Code *c, int label, double *energy) {
    train_sample_impl(W, w1t, G, c, label, energy, 1);
}

static void transpose_w1(const Params *W, v4 w1t[NO][HV]) {
    for (int j = 0; j < NH; j++)
        for (int k = 0; k < NO; k++) w1t[k][j / 4][j % 4] = W->w1[j][k / 4][k % 4];
}

/* ------------------------------------------------------------------ threads */

/* Each batch is a list of small tasks, claimed in order from one shared counter:
 *   n tasks          one training sample each, added into the claiming thread's G
 *   RSLICES tasks    one slice of the parameters each (whole cache lines): sum
 *                    the threads' partial gradients and apply the SGD step
 * Each thread loops: claim the next task id, wait until the previous phase is
 * complete, do the task, count it done. Nothing waits for a particular
 * thread, so a thread that loses its core (on the Orin the judge's NumPy
 * threads keep spinning for a while after scoring) holds up at most the one
 * task it has; the others take the rest. Waiting spins ~10 us, then sleeps on
 * a futex until the phase ends.
 *
 * Which thread takes which sample varies from run to run, so the order of the
 * float32 gradient sums, and the last bits of the result, can vary too. */
#define RSLICES 12

typedef struct {
    const Code *codes;
    const int64_t *labels;
    const int64_t *index;      /* sample indices, batches back to back */
    const long *batch_start;   /* nbatches + 1 offsets into index */
    long nbatches;
    int nthreads;
    long *task_start;          /* nbatches + 1: global id of each batch's first task */
    _Atomic long claim __attribute__((aligned(128)));   /* next task id */
    _Atomic int done __attribute__((aligned(128)));     /* tasks finished */
    _Atomic int sleepers;
    Params *G[MAXTHREADS];     /* each thread's partial gradient */
    long G_batch[MAXTHREADS];  /* the batch G[k] holds, -1 for none */
    double E[MAXTHREADS];      /* each thread's partial energy (last batch only) */
    Params *W;                 /* the shared parameters */
    double last_energy;        /* mean PC energy of the last batch (for check) */
} Trainer;

typedef struct { Trainer *tr; int id; } Worker;

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

/* Wait until at least `need` tasks are done. */
static void wait_done(Trainer *tr, int need) {
    if (atomic_load_explicit(&tr->done, memory_order_acquire) >= need) return;
    const double t0 = now_us();
    do {
        for (int i = 0; i < 64; i++) {
            if (atomic_load_explicit(&tr->done, memory_order_acquire) >= need) return;
            cpu_relax();
        }
    } while (now_us() - t0 < 10.0);
    for (;;) {
#ifdef __linux__
        atomic_fetch_add(&tr->sleepers, 1);
        int cur = atomic_load(&tr->done);
        if (cur < need) syscall(SYS_futex, (int *)&tr->done, FUTEX_WAIT_PRIVATE, cur, NULL, NULL, 0);
        atomic_fetch_sub(&tr->sleepers, 1);
#else
        sched_yield();
#endif
        if (atomic_load_explicit(&tr->done, memory_order_acquire) >= need) return;
    }
}

/* Count one task of batch b done; at the end of a phase, wake the sleepers. */
static void mark_done(Trainer *tr, long b, long n) {
    const int now = atomic_fetch_add(&tr->done, 1) + 1;
    if ((now == tr->task_start[b] + n || now == tr->task_start[b + 1]) && atomic_load(&tr->sleepers) > 0) {
#ifdef __linux__
        syscall(SYS_futex, (int *)&tr->done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#endif
    }
}

static void *worker_main(void *arg) {
    Worker *wk = arg;
    Trainer *tr = wk->tr;
    const int id = wk->id, nt = tr->nthreads;
    const long total = tr->task_start[tr->nbatches], last = tr->nbatches - 1;
    const int vecs = NPARAM / 4, lines = (vecs + 3) / 4;
    Params *G = tr->G[id];
    v4 w1t[NO][HV] __attribute__((aligned(64)));
    long b = 0, w1t_batch = -1;
    for (;;) {
        const long k = atomic_fetch_add_explicit(&tr->claim, 1, memory_order_relaxed);
        if (k >= total) break;
        while (k >= tr->task_start[b + 1]) b++;
        const long s0 = tr->batch_start[b], n = tr->batch_start[b + 1] - s0, local = k - tr->task_start[b];
        if (local < n) {                                    /* one training sample */
            wait_done(tr, (int)tr->task_start[b]);
            if (w1t_batch != b) { transpose_w1(tr->W, w1t); w1t_batch = b; }
            if (tr->G_batch[id] != b) { memset(G, 0, sizeof *G); tr->E[id] = 0; tr->G_batch[id] = b; }
            const long i = tr->index[s0 + local];
            if (b == last) train_sample_energy(tr->W, w1t, G, &tr->codes[i], (int)tr->labels[i], &tr->E[id]);
            else train_sample(tr->W, w1t, G, &tr->codes[i], (int)tr->labels[i]);
        } else {                                            /* one slice of the SGD step */
            wait_done(tr, (int)(tr->task_start[b] + n));
            const int r = (int)(local - n);
            const int p0 = 4 * (lines * r / RSLICES);
            int p1 = 4 * (lines * (r + 1) / RSLICES);
            if (p1 > vecs) p1 = vecs;
            const v4 *g[MAXTHREADS];
            int ng = 0;
            for (int t = 0; t < nt; t++)
                if (tr->G_batch[t] == b) g[ng++] = (const v4 *)tr->G[t];
            /* Reference: W -= lr * (-G / (n*T)), lr = 1. */
            const v4 scale = splat(1.0f / (float)(n * T));
            v4 *w = (v4 *)tr->W;
            for (int p = p0; p < p1; p++) {
                v4 s = g[0][p];
                for (int t = 1; t < ng; t++) s += g[t][p];
                w[p] += s * scale;
            }
            if (r == 0 && b == last) {
                double es = 0;
                for (int t = 0; t < nt; t++)
                    if (tr->G_batch[t] == b) es += tr->E[t];
                tr->last_energy = es / (double)(n * T);
            }
        }
        mark_done(tr, b, n);
    }
    return NULL;
}

/* Run all batches; leaves the trained parameters in net->p. Returns the last batch's energy. */
static double train(Net *net, const Code *codes, const int64_t *labels,
                    const int64_t *index, const long *batch_start, long nbatches, int nthreads) {
    Trainer *tr = aligned_alloc(128, (sizeof(Trainer) + 127) / 128 * 128);
    memset(tr, 0, sizeof *tr);
    tr->codes = codes; tr->labels = labels; tr->index = index;
    tr->batch_start = batch_start; tr->nbatches = nbatches; tr->nthreads = nthreads;
    tr->task_start = malloc(sizeof(long) * (nbatches + 1));
    tr->task_start[0] = 0;
    for (long b = 0; b < nbatches; b++)
        tr->task_start[b + 1] = tr->task_start[b] + (batch_start[b + 1] - batch_start[b]) + RSLICES;
    if (tr->task_start[nbatches] > INT_MAX) die("too many tasks");
    for (int k = 0; k < nthreads; k++) { tr->G[k] = new_params(); tr->G_batch[k] = -1; }
    tr->W = net->p;
    pthread_t th[MAXTHREADS];
    Worker wk[MAXTHREADS];
    for (int k = 0; k < nthreads; k++) wk[k] = (Worker){tr, k};
    for (int k = 1; k < nthreads; k++) pthread_create(&th[k], NULL, worker_main, &wk[k]);
    worker_main(&wk[0]);
    for (int k = 1; k < nthreads; k++) pthread_join(th[k], NULL);
    return tr->last_energy;
}

/* Free inference: no teacher, no feedback; output spike counts over 32 steps. */
static void spike_counts(const Net *net, const double *x, long n, long *counts) {
    const Params *W = net->p;
    const v4 one = splat(1.0f);
    for (long s = 0; s < n; s++) {
        uint64_t mask[T];
        encode(x + s * net->ni, net->ni, mask);
        v4 vh[HV], vo[OV], c[OV], hc[HV], oc[OV];
        for (int q = 0; q < HV; q++) vh[q] = splat(0.0f);
        for (int q = 0; q < OV; q++) vo[q] = c[q] = splat(0.0f);
        for (int t = 0; t < T; t++) {
            VSET(hc, splat(0.0f), HV);
            SUM_ROWS(hc, W->w0, mask[t], HV);
            VADD(hc, W->w0[NI], HV);
            v4i hbits = {0, 0, 0, 0};
            for (int q = 0; q < HV; q++) {
                v4 u = vh[q] + hc[q];
                v4i fire = u >= one;
                vh[q] = u - (v4)(fire & (v4i)one);
                hbits |= fire & BIT[q];
            }
            VSET(oc, splat(0.0f), OV);
            SUM_ROWS(oc, W->w1, hor(hbits), OV);
            VADD(oc, W->w1[NH], OV);
            for (int q = 0; q < OV; q++) {
                v4 u = vo[q] + oc[q];
                v4 sp = (v4)((u >= one) & (v4i)one);
                vo[q] = u - sp;
                c[q] += sp;
            }
        }
        for (int k = 0; k < net->no; k++) counts[s * net->no + k] = (long)c[k / 4][k % 4];
    }
}

static void net_init(Net *net, int ni, int nh, int no, const Npz *z) {
    if (ni > NI || nh > NH || no > NCLASS) die("network too large");
    net->ni = ni; net->nh = nh; net->no = no;
    net->p = new_params();
    memset(net->p, 0, sizeof(Params));
    double *w0 = get_f64(z, "weight_0", NULL), *b0 = get_f64(z, "bias_0", NULL);
    double *w1 = get_f64(z, "weight_1", NULL), *b1 = get_f64(z, "bias_1", NULL);
    float *p0, *p1;
    for (int i = 0; i <= ni; i++) {
        p0 = (float *)net->p->w0[i == ni ? NI : i];
        for (int j = 0; j < nh; j++) p0[j] = (float)(i == ni ? b0[j] : w0[i * nh + j]);
    }
    for (int j = 0; j <= nh; j++) {
        p1 = (float *)net->p->w1[j == nh ? NH : j];
        for (int k = 0; k < no; k++) p1[k] = (float)(j == nh ? b1[k] : w1[j * no + k]);
    }
    free(w0); free(b0); free(w1); free(b1);
}

static void put_params(FILE *f, const Net *net, const char *prefix) {
    const int ni = net->ni, nh = net->nh, no = net->no;
    double *w0 = malloc(sizeof(double) * ni * nh), *w1 = malloc(sizeof(double) * nh * no);
    double b0[NH], b1[NO];
    for (int i = 0; i <= ni; i++) {
        const float *r = (const float *)net->p->w0[i == ni ? NI : i];
        for (int j = 0; j < nh; j++) *(i == ni ? &b0[j] : &w0[i * nh + j]) = r[j];
    }
    for (int j = 0; j <= nh; j++) {
        const float *r = (const float *)net->p->w1[j == nh ? NH : j];
        for (int k = 0; k < no; k++) *(j == nh ? &b1[k] : &w1[j * no + k]) = r[k];
    }
    char name[64];
    long d[2];
    d[0] = ni; d[1] = nh; snprintf(name, sizeof name, "%sweight_0", prefix); put_f(f, name, 2, d, w0);
    d[0] = nh;            snprintf(name, sizeof name, "%sbias_0", prefix);   put_f(f, name, 1, d, b0);
    d[0] = nh; d[1] = no; snprintf(name, sizeof name, "%sweight_1", prefix); put_f(f, name, 2, d, w1);
    d[0] = no;            snprintf(name, sizeof name, "%sbias_1", prefix);   put_f(f, name, 1, d, b1);
    free(w0); free(w1);
}

static int thread_count(void) {
    const char *env = getenv("PCSNN_THREADS");
    long n = env ? atol(env) : sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 6) n = 6;       /* the Orin Nano has 6 cores; more only adds barrier traffic */
    if (n < 1) n = 1;
    return (int)n;
}

/* ------------------------------------------------------------------ commands */

static void cmd_run(const char *in_path, const char *out_path) {
    Npz z;
    npz_load(&z, in_path);
    long ntrain, nval, norder;
    double *x_train = get_f64(&z, "x_train", &ntrain);
    int64_t *y_train = get_i64(&z, "y_train", NULL);
    double *x_val = get_f64(&z, "x_val", &nval);
    int64_t *order = get_i64(&z, "epoch_order", &norder);
    ntrain /= 64; nval /= 64;
    const long epochs = norder / ntrain;
    Net net;
    net_init(&net, 64, 32, 10, &z);

    Code *codes = malloc(sizeof(Code) * ntrain);
    for (long s = 0; s < ntrain; s++) code_sample(x_train + s * 64, 64, &codes[s]);

    /* Each epoch_order row is cut into batches of 64; the last one has 53. */
    const long per_epoch = (ntrain + BATCH - 1) / BATCH, nb = epochs * per_epoch;
    long *starts = malloc(sizeof(long) * (nb + 1));
    long b = 0;
    for (long e = 0; e < epochs; e++)
        for (long s = 0; s < ntrain; s += BATCH) starts[b++] = e * ntrain + s;
    starts[nb] = epochs * ntrain;

    train(&net, codes, y_train, order, starts, nb, thread_count());

    const float *flat = (const float *)net.p;
    for (int p = 0; p < NPARAM; p++)
        if (!isfinite(flat[p])) die("non-finite final weights");
    long *counts = malloc(sizeof(long) * 10 * nval), *pred = malloc(sizeof(long) * nval);
    spike_counts(&net, x_val, nval, counts);
    for (long s = 0; s < nval; s++) {   /* argmax; ties and silence go to the smallest class */
        long best = 0;
        for (int k = 1; k < 10; k++)
            if (counts[s * 10 + k] > counts[s * 10 + best]) best = k;
        pred[s] = best;
    }
    FILE *f = fopen(out_path, "w");
    if (!f) die("cannot write output");
    put_params(f, &net, "");
    long d[1] = {nval};
    put_i(f, "predictions", 1, d, pred);
    fclose(f);
}

static void cmd_check(const char *in_path, const char *out_path) {
    Npz z;
    npz_load(&z, in_path);
    FILE *f = fopen(out_path, "w");
    if (!f) die("cannot write output");

    /* Case 1: four steps of one IF pair and its eligibility. The step-by-step
     * eligibility below exists only to print the trace history (the contest
     * allows this one exception); gradient_sum comes from the same backward
     * pass (ADJOINT + SCATTER) that full training uses. */
    double *pre = get_f64(&z, "pre", NULL), *err = get_f64(&z, "error", NULL);
    double *charge = get_f64(&z, "charge", NULL);
    {
        enum { S = 4, N = 2, I = 3 };  /* 2 inputs + bias */
        long spikes[S * N];
        double volt[S * N], elig[S * I * N], grad[I * N];
        double v[N] = {0}, ev[I][N] = {{0}}, etr[I][N] = {{0}};
        v4 g_hist[S][HV], e_hist[S][HV];
        memset(g_hist, 0, sizeof g_hist);
        memset(e_hist, 0, sizeof e_hist);
        for (int t = 0; t < S; t++) {
            for (int j = 0; j < N; j++) {
                double u = v[j] + charge[t * N + j];
                int s = u >= 1.0;
                v[j] = u - s;
                spikes[t * N + j] = s;
                volt[t * N + j] = v[j];
                const float g = surrogate(splat((float)u))[0];
                g_hist[t][0][j] = g;
                e_hist[t][0][j] = (float)err[t * N + j];
                for (int i = 0; i < I; i++) {
                    double p = i < 2 ? pre[t * 2 + i] : 1.0;
                    ev[i][j] += p;
                    double sp = ev[i][j] * g;
                    ev[i][j] -= sp;
                    etr[i][j] += (double)ALPHA * (sp - etr[i][j]);
                    elig[(t * I + i) * N + j] = etr[i][j];
                }
            }
        }
        /* Backward pass: sum_t e tr = sum_t pre rho; gradient_sum is its negative. */
        Params *G = new_params();
        memset(G, 0, sizeof *G);
        v4 mu[HV] = {0}, rho[HV] = {0};
        for (int t = S - 1; t >= 0; t--) {
            ADJOINT(mu, rho, e_hist[t], g_hist[t], HV);
            uint64_t m = (uint64_t)(pre[t * 2] != 0) | (uint64_t)(pre[t * 2 + 1] != 0) << 1;
            ADD_TO_ROWS(G->w0, m, rho, HV);
            VADD(G->w0[NI], rho, HV);
        }
        for (int i = 0; i < I; i++)
            for (int j = 0; j < N; j++) grad[i * N + j] = -(double)G->w0[i < 2 ? i : NI][0][j];
        free(G);
        long d3[3] = {S, I, N}, d2[2] = {S, N}, dg[2] = {I, N};
        put_i(f, "spikes", 2, d2, spikes);
        put_f(f, "voltage", 2, d2, volt);
        put_f(f, "eligibility", 3, d3, elig);
        put_f(f, "gradient_sum", 2, dg, grad);
    }

    /* Case 2: one SGD step of the 3-2-2 network through the full training code. */
    {
        long nx;
        double *x = get_f64(&z, "small_x", &nx);
        int64_t *y = get_i64(&z, "small_y", NULL);
        Net net;
        net_init(&net, 3, 2, 2, &z);
        const long n = nx / 3;
        Code *codes = malloc(sizeof(Code) * n);
        int64_t *index = malloc(sizeof(int64_t) * n);
        for (long s = 0; s < n; s++) { code_sample(x + s * 3, 3, &codes[s]); index[s] = s; }
        long starts[2] = {0, n};
        double energy = train(&net, codes, y, index, starts, 1, thread_count());
        put_header(f, "small_energy", 0, NULL);
        fprintf(f, "%.17g\n", energy);
        put_params(f, &net, "updated_");
        long *counts = malloc(sizeof(long) * n * 2), d2[2] = {n, 2};
        spike_counts(&net, x, n, counts);
        put_i(f, "small_counts", 2, d2, counts);
    }
    fclose(f);
}

int main(int argc, char **argv) {
    ALPHA = (float)(1.0 - exp(-0.5));
    if (argc != 4) die("usage: pcsnn run|check <in.npz> <out.txt>");
    if (!strcmp(argv[1], "run")) cmd_run(argv[2], argv[3]);
    else if (!strcmp(argv[1], "check")) cmd_check(argv[2], argv[3]);
    else die("unknown command");
    return 0;
}
