/* Causal PC-SNN contest submission: training and checks in plain C.

     pcsnn run   INPUTS.txt RESULT.txt
     pcsnn check CHECK.txt  CHECK_OUT.txt

   Both commands train with the same functions (train_batch, spike_counts).

   Model and rules: docs/causal_pc_math.md. Differences from the reference
   implementation, all allowed by docs/contest.md:
   - float32 arithmetic, written with 4-lane vector types (GCC/Clang vector
     extensions; NEON on the Orin).
   - Every network is padded to 64 inputs, 32 hidden and 16 outputs, so the
     small check network and the contest network run the same fixed-size code.
     Padded units have zero weights and bias: they never fire, their errors
     stay 0 and so do their gradients.
   - The weight gradient is gathered backward in time after each sample's
     32 forward steps instead of keeping a per-synapse eligibility trace.
     For synapse i->j the eligibility recursion only decays through the
     postsynaptic neuron j, so
         sum_t e_t lambda_t = sum_k a_{i,k} beta_{j,k}
     with, backward from t = 31 and zero beyond the window,
         eps_t  = alpha e_t + (1 - alpha) eps_{t+1}
         beta_t = g_t eps_t + (1 - g_t) beta_{t+1}
     (theta = 1). This is the same local gradient, summed in another order.
   - Spikes are 0/1, so charges and gradient sums only add the rows of the
     neurons that fired.
   - Input spikes depend only on the pixels, so they are computed once per run.
   The four-step eligibility check case is computed forward in time by
   check_eligibility(), as the rules allow when training does not keep
   per-step eligibility. */
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32  /* only for testing on Windows; the judge runs Linux */
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define T 32       /* time steps per sample */
#define NI 64      /* padded sizes; input spikes of a step fit one 64-bit mask */
#define NH 32
#define NO 12      /* 10 outputs fit in three 4-lane vectors */
#define HV (NH / 4)
#define OV (NO / 4)
#define TEACHER_EVERY 4
#define GAIN 8.0f
#define LEAK 0.25f
#define CLIP 0.5f
#define INPUT_GAIN 0.5f
#define BATCH 64
#define LR 1.0f

typedef float v4sf __attribute__((vector_size(16)));
typedef int32_t v4si __attribute__((vector_size(16)));

static float ALPHA;

typedef struct {
    int I, H, O;              /* real sizes */
    v4sf w0[NI][HV], b0[HV];  /* input -> hidden */
    v4sf w1[NH][OV], b1[OV];  /* hidden -> output */
    v4sf w1t[NO][HV];         /* w1 transposed, for the feedback */
} Net;

static inline v4sf splat(float s) { return (v4sf){s, s, s, s}; }
static inline v4sf select_v(v4si m, v4sf a, v4sf b) { return (v4sf)(((v4si)a & m) | ((v4si)b & ~m)); }
static inline v4sf spike_v(v4si m) { return (v4sf)(m & (v4si)splat(1.0f)); }

/* 1/d for d >= 1. On ARM: reciprocal estimate and two Newton steps (float precision,
   cheaper than a vector divide on the Cortex-A78). Elsewhere: a plain divide. */
static inline v4sf recip_v(v4sf d) {
#if defined(__aarch64__)
    float32x4_t x = (float32x4_t)d, r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return (v4sf)r;
#else
    return splat(1.0f) / d;
#endif
}

/* Surrogate slope at the pre-reset voltage u: 0.5 / (1 + |u - 1| / 0.5)^2. */
static inline v4sf slope_v(v4sf u) {
    const v4si absmask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    v4sf d = splat(1.0f) + (v4sf)((v4si)(u - splat(1.0f)) & absmask) * splat(2.0f);
    return splat(0.5f) * recip_v(d * d);
}
static inline float slope(float u) {
    float d = 1.0f + fabsf(u - 1.0f) * 2.0f;
    return 0.5f / (d * d);
}

/* bit 4q+l of a hidden spike mask is lane l of vector q */
static const v4si BITS[HV] = {
    {1 << 0, 1 << 1, 1 << 2, 1 << 3}, {1 << 4, 1 << 5, 1 << 6, 1 << 7},
    {1 << 8, 1 << 9, 1 << 10, 1 << 11}, {1 << 12, 1 << 13, 1 << 14, 1 << 15},
    {1 << 16, 1 << 17, 1 << 18, 1 << 19}, {1 << 20, 1 << 21, 1 << 22, 1 << 23},
    {1 << 24, 1 << 25, 1 << 26, 1 << 27}, {1 << 28, 1 << 29, 1 << 30, (int32_t)(1u << 31)}};

/* Input spikes of one sample, grouped. Inputs with the same 32-step spike train
   (pixels of equal brightness) form one group: a group's weight rows can be
   summed before the time loop, and its gradient summed before it is handed
   back to each member. Groups are found by comparing spike trains, not pixel
   values, so this is exact for any input. */
typedef struct {
    uint64_t fire[T];    /* bit g: group g fires at step t */
    uint32_t train[NI];  /* bit t: group g fires at step t */
    uint8_t ng;          /* number of groups with at least one spike */
    uint8_t off[NI + 1]; /* members of group g: mem[off[g]] .. mem[off[g+1]-1] */
    uint8_t mem[NI];
} Groups;

/* 0.5 * x is a multiple of 1/32 for these pixels, so float32 is exact. */
static void encode(const float *x, int I, Groups *gs) {
    float v[NI] = {0};
    uint32_t train[NI] = {0}, pat[NI];
    int group_of[NI], count[NI] = {0}, ng = 0;
    for (int t = 0; t < T; t++)
        for (int i = 0; i < I; i++) {
            float u = v[i] + INPUT_GAIN * x[i];
            if (u >= 1.0f) { train[i] |= 1u << t; u -= 1.0f; }
            v[i] = u;
        }
    for (int i = 0; i < I; i++) {
        group_of[i] = -1;
        if (!train[i]) continue;
        int g = 0;
        while (g < ng && pat[g] != train[i]) g++;
        if (g == ng) pat[ng++] = train[i];
        group_of[i] = g;
        count[g]++;
    }
    gs->ng = (uint8_t)ng;
    for (int g = 0; g < ng; g++) gs->train[g] = pat[g];
    gs->off[0] = 0;
    for (int g = 0; g < ng; g++) gs->off[g + 1] = (uint8_t)(gs->off[g] + count[g]);
    int fill[NI];
    for (int g = 0; g < ng; g++) fill[g] = gs->off[g];
    for (int i = 0; i < I; i++)
        if (group_of[i] >= 0) gs->mem[fill[group_of[i]]++] = (uint8_t)i;
    for (int t = 0; t < T; t++) {
        uint64_t m = 0;
        for (int g = 0; g < ng; g++) m |= (uint64_t)((pat[g] >> t) & 1u) << g;
        gs->fire[t] = m;
    }
}

/* One sample: 32 forward steps, then the backward gradient sums.
   g0: (NI+1) x HV and g1: (NH+1) x OV vectors; the last row is the bias.
   Adds sum_k a_k beta_k (= sum_t e_t lambda_t); the gradient is minus this. */
static void sample_grad(const Net *net, const Groups *gs, int label, v4sf *g0, v4sf *g1, double *energy) {
    const v4sf A = splat(ALPHA), ONE = splat(1.0f);
    const v4sf LO = splat(-CLIP), HI = splat(CLIP), GN = splat(GAIN), LK = splat(LEAK);
    const int ng = gs->ng;
    v4sf pv[HV] = {0}, rv[HV] = {0}, eh[HV] = {0}, fb[HV] = {0};
    v4sf ov[OV] = {0}, eo[OV] = {0}, target[OV] = {0};
    v4sf gp_s[T][HV], eh_s[T][HV], go_s[T][OV], eo_s[T][OV];
    v4sf hcs[T][HV];  /* input charge of every step, filled group by group */
    uint32_t hm_s[T];
    double en = 0.0;
    target[label / 4][label % 4] = 1.0f;
    for (int t = 0; t < T; t++)
        for (int q = 0; q < HV; q++) hcs[t][q] = net->b0[q];
    for (int g = 0; g < ng; g++) {  /* one loop per group, not per step: fewer mispredicted loop exits */
        v4sf w[HV] = {0};
        for (int k = gs->off[g]; k < gs->off[g + 1]; k++)
            for (int q = 0; q < HV; q++) w[q] += net->w0[gs->mem[k]][q];
        for (uint32_t m = gs->train[g]; m; m &= m - 1) {
            v4sf *h = hcs[__builtin_ctz(m)];
            for (int q = 0; q < HV; q++) h[q] += w[q];
        }
    }

    for (int t = 0; t < T; t++) {
        const v4sf *hc = hcs[t];
        v4si bits = {0};
        for (int q = 0; q < HV; q++) {
            v4sf up = pv[q] + hc[q];
            v4sf sp = spike_v(up >= ONE);
            pv[q] = up - sp;
            gp_s[t][q] = slope_v(up);
            v4sf ur = rv[q] + hc[q] + fb[q];
            v4si fired = ur >= ONE;
            v4sf sr = spike_v(fired);
            rv[q] = ur - sr;
            eh[q] += A * ((sr - sp) - eh[q]);
            eh_s[t][q] = eh[q];
            bits |= fired & BITS[q];
        }
        const uint32_t hm = (uint32_t)(bits[0] | bits[1] | bits[2] | bits[3]);
        hm_s[t] = hm;

        v4sf qo[OV], mo[OV];
        for (int r = 0; r < OV; r++) qo[r] = net->b1[r];
        for (uint32_t m = hm; m; m &= m - 1) {
            const v4sf *w = net->w1[__builtin_ctz(m)];
            for (int r = 0; r < OV; r++) qo[r] += w[r];
        }
        const int teach = (t % TEACHER_EVERY) == TEACHER_EVERY - 1;
        for (int r = 0; r < OV; r++) {
            v4sf uo = ov[r] + qo[r];
            v4sf so = spike_v(uo >= ONE);
            ov[r] = uo - so;
            v4sf tg = teach ? target[r] : splat(0.0f);
            eo[r] += A * ((tg - so) - eo[r]);
            eo_s[t][r] = eo[r];
            v4sf g = slope_v(uo);
            go_s[t][r] = g;
            mo[r] = eo[r] * g;
        }
        if (energy) {
            v4sf s2 = splat(0.0f);
            for (int q = 0; q < HV; q++) s2 += eh[q] * eh[q];
            for (int r = 0; r < OV; r++) s2 += eo[r] * eo[r];
            en += 0.5 * ((double)s2[0] + s2[1] + s2[2] + s2[3]);
        }
        /* feedback message through w1 transposed; rows >= O are zero. Unrolled so that
           each output's error is a constant lane (one multiply-add by element on ARM). */
        v4sf msg[HV] = {0};
#define MSG_ROW(k) for (int q = 0; q < HV; q++) msg[q] += net->w1t[k][q] * mo[(k) / 4][(k) % 4]
        MSG_ROW(0); MSG_ROW(1); MSG_ROW(2); MSG_ROW(3); MSG_ROW(4); MSG_ROW(5);
        MSG_ROW(6); MSG_ROW(7); MSG_ROW(8); MSG_ROW(9);
        if (net->O > 10) { MSG_ROW(10); MSG_ROW(11); }
#undef MSG_ROW
        for (int q = 0; q < HV; q++) {
            v4sf f = GN * msg[q] - LK * eh[q];
            f = select_v(f < LO, LO, f);
            fb[q] = select_v(f > HI, HI, f);
        }
    }
    if (energy) *energy += en;

    v4sf epsh[HV] = {0}, beth[HV] = {0}, sumh[HV] = {0};
    v4sf epso[OV] = {0}, beto[OV] = {0}, sumo[OV] = {0};
    v4sf bt[T][HV];  /* hidden beta of every step, picked up group by group afterwards */
    for (int t = T - 1; t >= 0; t--) {
        for (int q = 0; q < HV; q++) {
            epsh[q] += A * (eh_s[t][q] - epsh[q]);
            beth[q] += gp_s[t][q] * (epsh[q] - beth[q]);
            sumh[q] += beth[q];
            bt[t][q] = beth[q];
        }
        for (int r = 0; r < OV; r++) {
            epso[r] += A * (eo_s[t][r] - epso[r]);
            beto[r] += go_s[t][r] * (epso[r] - beto[r]);
            sumo[r] += beto[r];
        }
        for (uint32_t m = hm_s[t]; m; m &= m - 1) {
            v4sf *row = g1 + __builtin_ctz(m) * OV;
            for (int r = 0; r < OV; r++) row[r] += beto[r];
        }
    }
    for (int g = 0; g < ng; g++) {
        v4sf s[HV] = {0};
        for (uint32_t m = gs->train[g]; m; m &= m - 1)
            for (int q = 0; q < HV; q++) s[q] += bt[__builtin_ctz(m)][q];
        for (int k = gs->off[g]; k < gs->off[g + 1]; k++) {
            v4sf *row = g0 + gs->mem[k] * HV;
            for (int q = 0; q < HV; q++) row[q] += s[q];
        }
    }
    for (int q = 0; q < HV; q++) g0[NI * HV + q] += sumh[q];
    for (int r = 0; r < OV; r++) g1[NH * OV + r] += sumo[r];
}

/* ------------------------------------------------------------ threads
   A batch is cut into NCHUNK fixed chunks of samples. Threads claim chunks one
   at a time, so a thread that loses its core to another process (for example
   the judge's NumPy worker threads after it scores a run) just does fewer
   chunks instead of holding everyone up. Each chunk adds into its
   own buffer and the buffers are summed in chunk order, so the result does not
   depend on which thread did which chunk: a run is reproducible. The sum and
   the weight update are cut into pieces that threads claim the same way.
   Threads spin between batches: a batch takes about a hundred microseconds,
   less than waking a sleeping thread. The claim counters carry the batch
   number, so a thread that wakes up late cannot take work from the next batch. */
#define MAXT 32
#ifndef NCHUNK
#define NCHUNK 12
#endif
#define NPIECE 8
#define G0N ((NI + 1) * HV)  /* w0 rows then b0, the same layout as Net.w0, Net.b0 */
#define G1N ((NH + 1) * OV)  /* w1 rows then b1 */
#define GN (G0N + G1N)

#define ENC_CHUNKS 48
enum { JOB_TRAIN, JOB_ENCODE };

typedef struct {
    int job;
    Net *net;
    const int *idx, *labels;
    const Groups *groups;
    int n, want_energy, nthreads;
    const double *enc_x;  /* JOB_ENCODE: n rows of enc_dim pixels into enc_out */
    int enc_dim;
    Groups *enc_out;
    double energy[NCHUNK];
    atomic_int gen, quit, chunks_done, pieces_done;
    atomic_ullong chunk_next, piece_next;  /* batch number << 32 | next index */
} Pool;
static Pool pool;
static v4sf grad_buf[NCHUNK][GN];

static inline void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

/* Next index of a counter for batch gen, or -1 when it is used up or belongs to another batch. */
static int claim(atomic_ullong *ctr, uint32_t gen, int limit) {
    unsigned long long v = atomic_load_explicit(ctr, memory_order_acquire);
    for (;;) {
        if ((uint32_t)(v >> 32) != gen || (int)(uint32_t)v >= limit) return -1;
        if (atomic_compare_exchange_weak_explicit(ctr, &v, v + 1, memory_order_acq_rel, memory_order_acquire))
            return (int)(uint32_t)v;
    }
}

static void do_chunk(int c) {
    const int lo = c * pool.n / NCHUNK, hi = (c + 1) * pool.n / NCHUNK;
    v4sf *g = grad_buf[c];
    double en = 0.0;
    memset(g, 0, sizeof(grad_buf[0]));
    for (int s = lo; s < hi; s++) {
        const int row = pool.idx[s];
        sample_grad(pool.net, pool.groups + row, pool.labels[row], g, g + G0N, pool.want_energy ? &en : NULL);
    }
    pool.energy[c] = en;
}

/* Sum the chunk buffers over one piece of the gradient and apply it to the weights. */
static void do_piece(int p) {
    const int lo = p * GN / NPIECE, hi = (p + 1) * GN / NPIECE;
    const v4sf scale = splat(LR / (float)(pool.n * T));
    v4sf *w0 = &pool.net->w0[0][0], *w1 = &pool.net->w1[0][0];
    for (int v = lo; v < hi; v++) {
        v4sf s = grad_buf[0][v];
        for (int c = 1; c < NCHUNK; c++) s += grad_buf[c][v];
        if (v < G0N) w0[v] += scale * s;
        else w1[v - G0N] += scale * s;
    }
}

static void do_encode(int c) {
    float row[NI];
    for (int s = c * pool.n / ENC_CHUNKS; s < (c + 1) * pool.n / ENC_CHUNKS; s++) {
        for (int i = 0; i < pool.enc_dim; i++) row[i] = (float)pool.enc_x[(size_t)s * pool.enc_dim + i];
        encode(row, pool.enc_dim, pool.enc_out + s);
    }
}

static void work(uint32_t gen) {
    int c, p;
    if (pool.job == JOB_ENCODE) {
        while ((c = claim(&pool.chunk_next, gen, ENC_CHUNKS)) >= 0) {
            do_encode(c);
            atomic_fetch_add_explicit(&pool.chunks_done, 1, memory_order_release);
        }
        return;
    }
    while ((c = claim(&pool.chunk_next, gen, NCHUNK)) >= 0) {
        do_chunk(c);
        atomic_fetch_add_explicit(&pool.chunks_done, 1, memory_order_release);
    }
    while (atomic_load_explicit(&pool.chunks_done, memory_order_acquire) < NCHUNK) {
        if ((uint32_t)atomic_load_explicit(&pool.gen, memory_order_acquire) != gen) return;
        relax();
    }
    while ((p = claim(&pool.piece_next, gen, NPIECE)) >= 0) {
        do_piece(p);
        atomic_fetch_add_explicit(&pool.pieces_done, 1, memory_order_release);
    }
}

static void worker(int tid) {
    (void)tid;
    uint32_t seen = 0;
    for (;;) {
        uint32_t g;
        while ((g = (uint32_t)atomic_load_explicit(&pool.gen, memory_order_acquire)) == seen) relax();
        seen = g;
        if (atomic_load_explicit(&pool.quit, memory_order_acquire)) return;
        work(g);
    }
}

#ifdef _WIN32
static DWORD WINAPI thread_main(LPVOID arg) { worker((int)(intptr_t)arg); return 0; }
static void thread_start(int tid) { CloseHandle(CreateThread(NULL, 0, thread_main, (LPVOID)(intptr_t)tid, 0, NULL)); }
static int cpu_count(void) { SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }
#else
static void *thread_main(void *arg) { worker((int)(intptr_t)arg); return NULL; }
static int cpu_count(void) { return (int)sysconf(_SC_NPROCESSORS_ONLN); }
static void thread_start(int tid) {
    pthread_t th;
    pthread_create(&th, NULL, thread_main, (void *)(intptr_t)tid);
    pthread_detach(th);
}
#endif

/* Threads: PCSNN_THREADS if set, else one per online CPU (6 on the judging Orin). */
static void pool_start(void) {
    const char *env = getenv("PCSNN_THREADS");
    int n = env ? atoi(env) : cpu_count();
    if (n < 1) n = 1;
    if (n > MAXT) n = MAXT;
    pool.nthreads = n;
    for (int t = 1; t < n; t++) thread_start(t);
}

static void pool_stop(void) {
    atomic_store_explicit(&pool.quit, 1, memory_order_release);
    atomic_fetch_add_explicit(&pool.gen, 1, memory_order_release);
}

/* One SGD step on a batch. idx: sample rows; groups: input spikes per sample.
   Returns the PC energy of the batch when want_energy is set. */
static double train_batch(Net *net, const int *idx, int n, const Groups *groups,
                          const int *labels, int want_energy) {
    const uint32_t g = (uint32_t)atomic_load_explicit(&pool.gen, memory_order_relaxed) + 1;
    pool.job = JOB_TRAIN;
    pool.net = net; pool.idx = idx; pool.n = n; pool.groups = groups; pool.labels = labels;
    pool.want_energy = want_energy;
    atomic_store_explicit(&pool.chunks_done, 0, memory_order_relaxed);
    atomic_store_explicit(&pool.pieces_done, 0, memory_order_relaxed);
    atomic_store_explicit(&pool.chunk_next, (unsigned long long)g << 32, memory_order_relaxed);
    atomic_store_explicit(&pool.piece_next, (unsigned long long)g << 32, memory_order_relaxed);
    atomic_store_explicit(&pool.gen, (int)g, memory_order_release);
    work(g);
    while (atomic_load_explicit(&pool.pieces_done, memory_order_acquire) < NPIECE) relax();

    double energy = 0.0;
    for (int c = 0; c < NCHUNK; c++) energy += pool.energy[c];
    for (int k = 0; k < net->O; k++)
        for (int j = 0; j < NH; j++) net->w1t[k][j / 4][j % 4] = net->w1[j][k / 4][k % 4];
    return energy / (double)(n * T);
}

/* Free inference: no teacher, no feedback. counts: n x O output spikes. */
static void spike_counts(const Net *net, const Groups *groups, int n, int *counts) {
    const v4sf ONE = splat(1.0f);
    v4sf wg[NI][HV];
    for (int s = 0; s < n; s++) {
        const Groups *gs = groups + s;
        v4sf hv[HV] = {0}, ov[OV] = {0}, c[OV] = {0};
        for (int g = 0; g < gs->ng; g++) {
            for (int q = 0; q < HV; q++) wg[g][q] = splat(0.0f);
            for (int k = gs->off[g]; k < gs->off[g + 1]; k++)
                for (int q = 0; q < HV; q++) wg[g][q] += net->w0[gs->mem[k]][q];
        }
        for (int t = 0; t < T; t++) {
            v4sf hc[HV];
            for (int q = 0; q < HV; q++) hc[q] = net->b0[q];
            for (uint64_t m = gs->fire[t]; m; m &= m - 1) {
                const v4sf *w = wg[__builtin_ctzll(m)];
                for (int q = 0; q < HV; q++) hc[q] += w[q];
            }
            v4si bits = {0};
            for (int q = 0; q < HV; q++) {
                v4sf u = hv[q] + hc[q];
                v4si fired = u >= ONE;
                hv[q] = u - spike_v(fired);
                bits |= fired & BITS[q];
            }
            v4sf qo[OV];
            for (int r = 0; r < OV; r++) qo[r] = net->b1[r];
            for (uint32_t m = (uint32_t)(bits[0] | bits[1] | bits[2] | bits[3]); m; m &= m - 1) {
                const v4sf *w = net->w1[__builtin_ctz(m)];
                for (int r = 0; r < OV; r++) qo[r] += w[r];
            }
            for (int r = 0; r < OV; r++) {
                v4sf u = ov[r] + qo[r];
                v4sf so = spike_v(u >= ONE);
                ov[r] = u - so;
                c[r] += so;
            }
        }
        for (int k = 0; k < net->O; k++) counts[s * net->O + k] = (int)c[k / 4][k % 4];
    }
}

/* ------------------------------------------------------------ text I/O */
typedef struct { char name[32]; int ndim, dims[4]; long count; double *v; } Arr;
typedef struct { Arr a[32]; int n; } Arrs;

static char *read_file(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(*len + 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(1); }
    buf[*len] = 0; fclose(f);
    return buf;
}

static const double P10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                             1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

/* Parse one number. Short decimals use mantissa / 10^k, which is exact
   (correctly rounded, like strtod) when both are exact doubles; anything else goes to strtod. */
static double parse_num(char **p) {
    char *s = *p;
    while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
    char *start = s;
    int neg = 0;
    if (*s == '-') { neg = 1; s++; } else if (*s == '+') s++;
    uint64_t m = 0; int digits = 0, frac = 0, dot = 0;
    for (;; s++) {
        if (*s >= '0' && *s <= '9') {
            if (m || *s != '0') digits++;
            m = m * 10 + (uint64_t)(*s - '0');
            if (dot) frac++;
        } else if (*s == '.' && !dot) dot = 1;
        else break;
    }
    if (*s == 'e' || *s == 'E' || *s == 'n' || *s == 'i' || digits > 15 || frac > 22) {
        double v = strtod(start, &s);
        *p = s;
        return v;
    }
    *p = s;
    double v = (double)m / P10[frac];
    return neg ? -v : v;
}

static void parse_text(const char *path, Arrs *out) {
    long len;
    char *buf = read_file(path, &len), *p = buf;
    out->n = 0;
    while (1) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (!*p) break;
        Arr *a = &out->a[out->n++];
        int k = 0;
        while (*p && *p != ' ' && *p != '\n' && *p != '\r' && k < 31) a->name[k++] = *p++;
        a->name[k] = 0;
        a->ndim = 0; a->count = 1;
        while (*p == ' ' || *p == '\t') p++;
        while (*p && *p != '\n' && *p != '\r') {
            a->dims[a->ndim] = (int)strtol(p, &p, 10);
            a->count *= a->dims[a->ndim++];
            while (*p == ' ' || *p == '\t') p++;
        }
        a->v = malloc(sizeof(double) * (a->count ? a->count : 1));
        for (long i = 0; i < a->count; i++) a->v[i] = parse_num(&p);
    }
    free(buf);
}

static Arr *get(Arrs *as, const char *name) {
    for (int i = 0; i < as->n; i++)
        if (!strcmp(as->a[i].name, name)) return &as->a[i];
    fprintf(stderr, "missing array %s\n", name);
    exit(1);
}

/* One array in the contest's text format, from floats (v) or ints (iv). */
static void write_arr(FILE *f, const char *name, int ndim, const int *dims, const float *v, const int *iv) {
    long count = 1, last = 1;
    fprintf(f, "%s", name);
    for (int d = 0; d < ndim; d++) { fprintf(f, " %d", dims[d]); count *= dims[d]; }
    fprintf(f, "\n");
    if (ndim) last = dims[ndim - 1];
    for (long i = 0; i < count; i++) {
        if (iv) fprintf(f, "%d", iv[i]); else fprintf(f, "%.9g", (double)v[i]);
        fputc((i + 1) % last == 0 ? '\n' : ' ', f);
    }
}

static Net *net_load(Arrs *as, const char *prefix) {
    char name[64];
    snprintf(name, sizeof name, "%sweight_0", prefix); Arr *w0 = get(as, name);
    snprintf(name, sizeof name, "%sweight_1", prefix); Arr *w1 = get(as, name);
    snprintf(name, sizeof name, "%sbias_0", prefix); Arr *b0 = get(as, name);
    snprintf(name, sizeof name, "%sbias_1", prefix); Arr *b1 = get(as, name);
    const int I = w0->dims[0], H = w0->dims[1], O = w1->dims[1];
    if (I > NI || H > NH || O > NO) { fprintf(stderr, "network larger than %dx%dx%d\n", NI, NH, NO); exit(1); }
    Net *net = calloc(1, sizeof(Net));
    net->I = I; net->H = H; net->O = O;
    for (int i = 0; i < I; i++)
        for (int j = 0; j < H; j++) net->w0[i][j / 4][j % 4] = (float)w0->v[i * H + j];
    for (int j = 0; j < H; j++) net->b0[j / 4][j % 4] = (float)b0->v[j];
    for (int j = 0; j < H; j++)
        for (int k = 0; k < O; k++) {
            net->w1[j][k / 4][k % 4] = (float)w1->v[j * O + k];
            net->w1t[k][j / 4][j % 4] = net->w1[j][k / 4][k % 4];
        }
    for (int k = 0; k < O; k++) net->b1[k / 4][k % 4] = (float)b1->v[k];
    return net;
}

static void net_write(FILE *f, const Net *net, const char *prefix) {
    const int I = net->I, H = net->H, O = net->O;
    char name[64];
    float *buf = malloc(sizeof(float) * NI * NH);
    int d0[2] = {I, H}, d1[2] = {H, O};
    for (int i = 0; i < I; i++)
        for (int j = 0; j < H; j++) buf[i * H + j] = net->w0[i][j / 4][j % 4];
    snprintf(name, sizeof name, "%sweight_0", prefix); write_arr(f, name, 2, d0, buf, NULL);
    for (int j = 0; j < H; j++) buf[j] = net->b0[j / 4][j % 4];
    snprintf(name, sizeof name, "%sbias_0", prefix); write_arr(f, name, 1, &d0[1], buf, NULL);
    for (int j = 0; j < H; j++)
        for (int k = 0; k < O; k++) buf[j * O + k] = net->w1[j][k / 4][k % 4];
    snprintf(name, sizeof name, "%sweight_1", prefix); write_arr(f, name, 2, d1, buf, NULL);
    for (int k = 0; k < O; k++) buf[k] = net->b1[k / 4][k % 4];
    snprintf(name, sizeof name, "%sbias_1", prefix); write_arr(f, name, 1, &d1[1], buf, NULL);
    free(buf);
}

/* Input spike groups of every sample, spread over the thread pool (pool_start first). */
static Groups *encode_all(const Arr *x, int n, int I) {
    Groups *gs = malloc(sizeof(Groups) * (size_t)n);
    const uint32_t g = (uint32_t)atomic_load_explicit(&pool.gen, memory_order_relaxed) + 1;
    pool.job = JOB_ENCODE;
    pool.n = n; pool.enc_x = x->v; pool.enc_dim = I; pool.enc_out = gs;
    atomic_store_explicit(&pool.chunks_done, 0, memory_order_relaxed);
    atomic_store_explicit(&pool.chunk_next, (unsigned long long)g << 32, memory_order_relaxed);
    atomic_store_explicit(&pool.gen, (int)g, memory_order_release);
    work(g);
    while (atomic_load_explicit(&pool.chunks_done, memory_order_acquire) < ENC_CHUNKS) relax();
    return gs;
}

/* ------------------------------------------------------------ commands */
static void cmd_run(const char *in_path, const char *out_path) {
    Arrs as;
    parse_text(in_path, &as);
    Net *net = net_load(&as, "");
    Arr *xt = get(&as, "x_train"), *yt = get(&as, "y_train"), *xv = get(&as, "x_val");
    Arr *order = get(&as, "epoch_order");
    const int ntrain = xt->dims[0], nval = xv->dims[0], I = net->I;
    const int epochs = order->dims[0], per = order->dims[1];
    pool_start();
    Groups *mt = encode_all(xt, ntrain, I), *mv = encode_all(xv, nval, I);
    int *labels = malloc(sizeof(int) * ntrain), *idx = malloc(sizeof(int) * per);
    for (int s = 0; s < ntrain; s++) labels[s] = (int)yt->v[s];
    for (int e = 0; e < epochs; e++) {
        for (int s = 0; s < per; s++) idx[s] = (int)order->v[(size_t)e * per + s];
        for (int start = 0; start < per; start += BATCH) {
            int n = per - start < BATCH ? per - start : BATCH;
            train_batch(net, idx + start, n, mt, labels, 0);
        }
    }
    pool_stop();
    int *counts = malloc(sizeof(int) * nval * net->O), *pred = malloc(sizeof(int) * nval);
    spike_counts(net, mv, nval, counts);
    for (int s = 0; s < nval; s++) {
        int best = 0;
        for (int k = 1; k < net->O; k++)
            if (counts[s * net->O + k] > counts[s * net->O + best]) best = k;
        pred[s] = best;
    }
    FILE *f = fopen(out_path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_path); exit(1); }
    net_write(f, net, "");
    write_arr(f, "predictions", 1, &nval, NULL, pred);
    fclose(f);
}

/* Four steps of one IF pair and one eligibility trace, forward in time as in the math notes. */
static void check_eligibility(Arrs *as, FILE *f) {
    Arr *pre = get(as, "pre"), *err = get(as, "error"), *chg = get(as, "charge");
    const int steps = pre->dims[0], nin = pre->dims[1], nout = chg->dims[1];
    if (nin > NI || nout > NO) { fprintf(stderr, "eligibility case too large\n"); exit(1); }
    float v[NO] = {0}, volt[NI + 1][NO] = {{0}}, trace[NI + 1][NO] = {{0}}, grad[NI + 1][NO] = {{0}};
    int *spk = malloc(sizeof(int) * steps * nout);
    float *vout = malloc(sizeof(float) * steps * nout), *el = malloc(sizeof(float) * steps * (nin + 1) * nout);
    for (int t = 0; t < steps; t++) {
        float g[NO];
        for (int j = 0; j < nout; j++) {
            float u = v[j] + (float)chg->v[t * nout + j];
            int s = u >= 1.0f;
            v[j] = u - (s ? 1.0f : 0.0f);
            g[j] = slope(u);
            spk[t * nout + j] = s;
            vout[t * nout + j] = v[j];
        }
        for (int i = 0; i <= nin; i++) {
            float a = i < nin ? (float)pre->v[t * nin + i] : 1.0f;
            for (int j = 0; j < nout; j++) {
                volt[i][j] += a;
                float k = volt[i][j] * g[j];
                volt[i][j] -= k;
                trace[i][j] += ALPHA * (k - trace[i][j]);
                grad[i][j] -= (float)err->v[t * nout + j] * trace[i][j];
                el[(t * (nin + 1) + i) * nout + j] = trace[i][j];
            }
        }
    }
    float gs[(NI + 1) * NO];
    for (int i = 0; i <= nin; i++)
        for (int j = 0; j < nout; j++) gs[i * nout + j] = grad[i][j];
    int d2[2] = {steps, nout}, d3[3] = {steps, nin + 1, nout}, dg[2] = {nin + 1, nout};
    write_arr(f, "spikes", 2, d2, NULL, spk);
    write_arr(f, "voltage", 2, d2, vout, NULL);
    write_arr(f, "eligibility", 3, d3, el, NULL);
    write_arr(f, "gradient_sum", 2, dg, gs, NULL);
}

static void cmd_check(const char *in_path, const char *out_path) {
    Arrs as;
    parse_text(in_path, &as);
    FILE *f = fopen(out_path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_path); exit(1); }
    check_eligibility(&as, f);

    /* One SGD step of the small network on three samples, then free inference. */
    Net *net = net_load(&as, "");
    Arr *x = get(&as, "small_x"), *y = get(&as, "small_y");
    const int n = x->dims[0];
    pool_start();
    Groups *masks = encode_all(x, n, net->I);
    int labels[BATCH], idx[BATCH];
    for (int s = 0; s < n; s++) { labels[s] = (int)y->v[s]; idx[s] = s; }
    double energy = train_batch(net, idx, n, masks, labels, 1);
    pool_stop();
    float e = (float)energy;
    write_arr(f, "small_energy", 0, NULL, &e, NULL);
    net_write(f, net, "updated_");
    int *counts = malloc(sizeof(int) * n * net->O), dc[2] = {n, net->O};
    spike_counts(net, masks, n, counts);
    write_arr(f, "small_counts", 2, dc, NULL, counts);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: pcsnn run|check IN.txt OUT.txt\n"); return 2; }
    ALPHA = (float)(1.0 - exp(-0.5));
    if (!strcmp(argv[1], "run")) cmd_run(argv[2], argv[3]);
    else if (!strcmp(argv[1], "check")) cmd_check(argv[2], argv[3]);
    else { fprintf(stderr, "unknown command %s\n", argv[1]); return 2; }
    return 0;
}
