/* Causal PC-SNN contest submission: training and checks in plain C.

     pcsnn run   INPUTS.txt RESULT.txt
     pcsnn check CHECK.txt  CHECK_OUT.txt

   Both commands train with the same functions (train_batch, spike_counts).

   Model and rules: docs/causal_pc_math.md. Differences from the reference
   implementation, all allowed by docs/contest.md:
   - float32 arithmetic.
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

#define T 32       /* time steps per sample */
#define MAXI 64    /* spikes of a layer are kept as one 64-bit mask per step */
#define MAXH 64
#define OP 16      /* output rows are padded to 16 lanes */
#define TEACHER_EVERY 4
#define GAIN 8.0f
#define LEAK 0.25f
#define CLIP 0.5f
#define INPUT_GAIN 0.5f
#define BATCH 64
#define LR 1.0f

typedef float real;
static real ALPHA;

/* Padded outputs (index >= O) have zero weights and bias, so they never fire,
   their error stays 0 and their gradient is 0. */
typedef struct {
    int I, H, O;
    real *w0, *b0;  /* I x H, H */
    real *w1, *b1;  /* H x OP, OP */
    real *w1t;      /* O x H copy of w1, for the feedback */
} Net;

static inline real slope(real u) {
    real d = 1.0f + fabsf(u - 1.0f) * 2.0f;
    return 0.5f / (d * d);
}

/* Spikes of the input IF neurons for one sample, as bit masks per step.
   0.5 * x is a multiple of 1/32 for these pixels, so float32 is exact. */
static void encode(const real *x, int I, uint64_t *mask) {
    real v[MAXI] = {0};
    for (int t = 0; t < T; t++) {
        uint64_t m = 0;
        for (int i = 0; i < I; i++) {
            real u = v[i] + INPUT_GAIN * x[i];
            if (u >= 1.0f) { m |= 1ull << i; u -= 1.0f; }
            v[i] = u;
        }
        mask[t] = m;
    }
}

/* One sample: 32 forward steps, then the backward gradient sums.
   g0: (I+1) x H and g1: (H+1) x OP; the last row is the bias.
   Adds sum_k a_k beta_k (= sum_t e_t lambda_t); the gradient is minus this. */
static inline __attribute__((always_inline)) void sample_grad(
    const int I, const int H, const int O, const Net *net, const uint64_t *in, int label,
    real *g0, real *g1, double *energy)
{
    const real a = ALPHA, b = 1.0f - ALPHA;
    real pv[MAXH] = {0}, rv[MAXH] = {0}, eh[MAXH] = {0}, fb[MAXH] = {0};
    real ov[OP] = {0}, eo[OP] = {0};
    real gp_s[T][MAXH], eh_s[T][MAXH], go_s[T][OP], eo_s[T][OP];
    uint64_t hm_s[T];
    double en = 0.0;

    for (int t = 0; t < T; t++) {
        real hc[MAXH];
        for (int j = 0; j < H; j++) hc[j] = net->b0[j];
        for (uint64_t m = in[t]; m; m &= m - 1) {
            const real *w = net->w0 + __builtin_ctzll(m) * H;
            for (int j = 0; j < H; j++) hc[j] += w[j];
        }
        real sr[MAXH];
        for (int j = 0; j < H; j++) {
            real up = pv[j] + hc[j];
            real sp = up >= 1.0f ? 1.0f : 0.0f;
            pv[j] = up - sp;
            gp_s[t][j] = slope(up);
            real ur = rv[j] + hc[j] + fb[j];
            real s = ur >= 1.0f ? 1.0f : 0.0f;
            rv[j] = ur - s;
            sr[j] = s;
            eh[j] += a * ((s - sp) - eh[j]);
            eh_s[t][j] = eh[j];
        }
        uint64_t hm = 0;
        for (int j = 0; j < H; j++) hm |= (uint64_t)(sr[j] > 0.5f) << j;
        hm_s[t] = hm;

        real q[OP], mo[OP];
        for (int k = 0; k < OP; k++) q[k] = net->b1[k];
        for (uint64_t m = hm; m; m &= m - 1) {
            const real *w = net->w1 + __builtin_ctzll(m) * OP;
            for (int k = 0; k < OP; k++) q[k] += w[k];
        }
        const int teach = (t % TEACHER_EVERY) == TEACHER_EVERY - 1;
        for (int k = 0; k < OP; k++) {
            real uo = ov[k] + q[k];
            real so = uo >= 1.0f ? 1.0f : 0.0f;
            ov[k] = uo - so;
            real target = (teach && k == label) ? 1.0f : 0.0f;
            eo[k] += a * ((target - so) - eo[k]);
            eo_s[t][k] = eo[k];
            real g = slope(uo);
            go_s[t][k] = g;
            mo[k] = eo[k] * g;
        }
        if (energy) {
            double s2 = 0.0;
            for (int j = 0; j < H; j++) s2 += (double)eh[j] * eh[j];
            for (int k = 0; k < OP; k++) s2 += (double)eo[k] * eo[k];
            en += 0.5 * s2;
        }
        real msg[MAXH];
        for (int j = 0; j < H; j++) msg[j] = 0.0f;
        for (int k = 0; k < O; k++) {
            const real *w = net->w1t + k * H;
            for (int j = 0; j < H; j++) msg[j] += mo[k] * w[j];
        }
        for (int j = 0; j < H; j++) {
            real f = GAIN * msg[j] - LEAK * eh[j];
            fb[j] = f < -CLIP ? -CLIP : (f > CLIP ? CLIP : f);
        }
    }
    if (energy) *energy += en;

    real epsh[MAXH] = {0}, beth[MAXH] = {0}, epso[OP] = {0}, beto[OP] = {0};
    for (int t = T - 1; t >= 0; t--) {
        for (int j = 0; j < H; j++) {
            epsh[j] = a * eh_s[t][j] + b * epsh[j];
            real g = gp_s[t][j];
            beth[j] = g * epsh[j] + (1.0f - g) * beth[j];
        }
        for (uint64_t m = in[t]; m; m &= m - 1) {
            real *row = g0 + __builtin_ctzll(m) * H;
            for (int j = 0; j < H; j++) row[j] += beth[j];
        }
        real *brow = g0 + I * H;
        for (int j = 0; j < H; j++) brow[j] += beth[j];
        for (int k = 0; k < OP; k++) {
            epso[k] = a * eo_s[t][k] + b * epso[k];
            real g = go_s[t][k];
            beto[k] = g * epso[k] + (1.0f - g) * beto[k];
        }
        for (uint64_t m = hm_s[t]; m; m &= m - 1) {
            real *row = g1 + __builtin_ctzll(m) * OP;
            for (int k = 0; k < OP; k++) row[k] += beto[k];
        }
        real *orow = g1 + H * OP;
        for (int k = 0; k < OP; k++) orow[k] += beto[k];
    }
}

/* ------------------------------------------------------------ threads
   Each batch is split into fixed contiguous slices, one per thread, and the
   slices' gradients are added in thread order, so a run is reproducible for a
   given thread count. Threads spin between batches: a batch takes tens of
   microseconds, less than waking a sleeping thread. */
#define MAXT 32

typedef struct {
    Net *net;
    const int *idx, *labels;
    const uint64_t *masks;
    int n, want_energy, nthreads;
    real *g0[MAXT], *g1[MAXT];
    double energy[MAXT];
    atomic_int gen, done, quit;
} Pool;
static Pool pool;

static inline void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

static inline __attribute__((always_inline)) void slice_dims(const int I, const int H, const int O, int tid) {
    const int lo = tid * pool.n / pool.nthreads, hi = (tid + 1) * pool.n / pool.nthreads;
    real *g0 = pool.g0[tid], *g1 = pool.g1[tid];
    double en = 0.0;
    memset(g0, 0, sizeof(real) * (I + 1) * H);
    memset(g1, 0, sizeof(real) * (H + 1) * OP);
    for (int s = lo; s < hi; s++) {
        const int row = pool.idx[s];
        sample_grad(I, H, O, pool.net, pool.masks + (size_t)row * T, pool.labels[row], g0, g1,
                    pool.want_energy ? &en : NULL);
    }
    pool.energy[tid] = en;
}

static void slice(int tid) {
    const Net *net = pool.net;
    if (net->I == 64 && net->H == 32 && net->O == 10)  /* the contest size, specialised */
        slice_dims(64, 32, 10, tid);
    else
        slice_dims(net->I, net->H, net->O, tid);
}

static void worker(int tid) {
    int seen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&pool.gen, memory_order_acquire)) == seen) relax();
        seen = g;
        if (atomic_load_explicit(&pool.quit, memory_order_acquire)) return;
        slice(tid);
        atomic_fetch_add_explicit(&pool.done, 1, memory_order_release);
    }
}

#ifdef _WIN32
static DWORD WINAPI thread_main(LPVOID arg) { worker((int)(intptr_t)arg); return 0; }
static void thread_start(int tid) { CloseHandle(CreateThread(NULL, 0, thread_main, (LPVOID)(intptr_t)tid, 0, NULL)); }
static int cpu_count(void) { SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }
#else
static void *thread_main(void *arg) { worker((int)(intptr_t)arg); return NULL; }
static void thread_start(int tid) {
    pthread_t th;
    pthread_create(&th, NULL, thread_main, (void *)(intptr_t)tid);
    pthread_detach(th);
}
static int cpu_count(void) { return (int)sysconf(_SC_NPROCESSORS_ONLN); }
#endif

/* Threads: PCSNN_THREADS if set, else one per online CPU (6 on the judging Orin). */
static void pool_start(void) {
    const char *env = getenv("PCSNN_THREADS");
    int n = env ? atoi(env) : cpu_count();
    if (n < 1) n = 1;
    if (n > MAXT) n = MAXT;
    pool.nthreads = n;
    for (int t = 0; t < n; t++) {
        pool.g0[t] = malloc(sizeof(real) * (MAXI + 1) * MAXH);
        pool.g1[t] = malloc(sizeof(real) * (MAXH + 1) * OP);
    }
    for (int t = 1; t < n; t++) thread_start(t);
}

static void pool_stop(void) {
    atomic_store_explicit(&pool.quit, 1, memory_order_release);
    atomic_fetch_add_explicit(&pool.gen, 1, memory_order_release);
}

/* One SGD step on a batch. idx: sample rows; masks: input spikes per sample.
   Returns the PC energy of the batch when want_energy is set. */
static double train_batch(Net *net, const int *idx, int n, const uint64_t *masks,
                          const int *labels, int want_energy) {
    const int I = net->I, H = net->H, O = net->O, nt = pool.nthreads;
    pool.net = net; pool.idx = idx; pool.n = n; pool.masks = masks; pool.labels = labels;
    pool.want_energy = want_energy;
    if (nt > 1) {
        atomic_store_explicit(&pool.done, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&pool.gen, 1, memory_order_release);
    }
    slice(0);
    while (atomic_load_explicit(&pool.done, memory_order_acquire) < nt - 1) relax();

    real *g0 = pool.g0[0], *g1 = pool.g1[0];
    double energy = pool.energy[0];
    for (int t = 1; t < nt; t++) {
        const real *a0 = pool.g0[t], *a1 = pool.g1[t];
        for (int i = 0; i < (I + 1) * H; i++) g0[i] += a0[i];
        for (int i = 0; i < (H + 1) * OP; i++) g1[i] += a1[i];
        energy += pool.energy[t];
    }
    const real scale = LR / (real)(n * T);
    for (int i = 0; i < I * H; i++) net->w0[i] += scale * g0[i];
    for (int j = 0; j < H; j++) net->b0[j] += scale * g0[I * H + j];
    for (int j = 0; j < H; j++)
        for (int k = 0; k < O; k++) {
            net->w1[j * OP + k] += scale * g1[j * OP + k];
            net->w1t[k * H + j] = net->w1[j * OP + k];
        }
    for (int k = 0; k < O; k++) net->b1[k] += scale * g1[H * OP + k];
    return energy / (double)(n * T);
}

/* Free inference: no teacher, no feedback. counts: n x O output spikes. */
static void spike_counts(const Net *net, const uint64_t *masks, int n, int *counts) {
    const int H = net->H, O = net->O;
    for (int s = 0; s < n; s++) {
        const uint64_t *in = masks + (size_t)s * T;
        real hv[MAXH] = {0}, ov[OP] = {0};
        int c[OP] = {0};
        for (int t = 0; t < T; t++) {
            real hc[MAXH];
            for (int j = 0; j < H; j++) hc[j] = net->b0[j];
            for (uint64_t m = in[t]; m; m &= m - 1) {
                const real *w = net->w0 + __builtin_ctzll(m) * H;
                for (int j = 0; j < H; j++) hc[j] += w[j];
            }
            uint64_t hm = 0;
            for (int j = 0; j < H; j++) {
                real u = hv[j] + hc[j];
                real sh = u >= 1.0f ? 1.0f : 0.0f;
                hv[j] = u - sh;
                hm |= (uint64_t)(sh > 0.5f) << j;
            }
            real q[OP];
            for (int k = 0; k < OP; k++) q[k] = net->b1[k];
            for (uint64_t m = hm; m; m &= m - 1) {
                const real *w = net->w1 + __builtin_ctzll(m) * OP;
                for (int k = 0; k < OP; k++) q[k] += w[k];
            }
            for (int k = 0; k < OP; k++) {
                real u = ov[k] + q[k];
                int fired = u >= 1.0f;
                ov[k] = u - (fired ? 1.0f : 0.0f);
                c[k] += fired;
            }
        }
        for (int k = 0; k < O; k++) counts[s * O + k] = c[k];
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

/* One array in the contest's text format; stride lets a padded row be written unpadded. */
static void write_arr(FILE *f, const char *name, int ndim, const int *dims, const real *v,
                      const int *iv, int stride) {
    long count = 1, last = 1;
    fprintf(f, "%s", name);
    for (int d = 0; d < ndim; d++) { fprintf(f, " %d", dims[d]); count *= dims[d]; }
    fprintf(f, "\n");
    if (ndim) last = dims[ndim - 1];
    if (!stride) stride = (int)last;
    for (long i = 0; i < count; i++) {
        long at = (i / last) * stride + i % last;
        if (iv) fprintf(f, "%d", iv[at]); else fprintf(f, "%.9g", (double)v[at]);
        fputc((i + 1) % last == 0 ? '\n' : ' ', f);
    }
}

static void net_alloc(Net *net, int I, int H, int O) {
    if (I > MAXI || H > MAXH || O > OP) { fprintf(stderr, "network too large\n"); exit(1); }
    net->I = I; net->H = H; net->O = O;
    net->w0 = calloc((size_t)I * H, sizeof(real)); net->b0 = calloc(H, sizeof(real));
    net->w1 = calloc((size_t)H * OP, sizeof(real)); net->b1 = calloc(OP, sizeof(real));
    net->w1t = calloc((size_t)O * H, sizeof(real));
}

static void net_load(Net *net, Arrs *as, const char *prefix) {
    char name[64];
    snprintf(name, sizeof name, "%sweight_0", prefix); Arr *w0 = get(as, name);
    snprintf(name, sizeof name, "%sweight_1", prefix); Arr *w1 = get(as, name);
    snprintf(name, sizeof name, "%sbias_0", prefix); Arr *b0 = get(as, name);
    snprintf(name, sizeof name, "%sbias_1", prefix); Arr *b1 = get(as, name);
    int I = w0->dims[0], H = w0->dims[1], O = w1->dims[1];
    net_alloc(net, I, H, O);
    for (long i = 0; i < (long)I * H; i++) net->w0[i] = (real)w0->v[i];
    for (int j = 0; j < H; j++) net->b0[j] = (real)b0->v[j];
    for (int j = 0; j < H; j++)
        for (int k = 0; k < O; k++) {
            net->w1[j * OP + k] = (real)w1->v[j * O + k];
            net->w1t[k * H + j] = net->w1[j * OP + k];
        }
    for (int k = 0; k < O; k++) net->b1[k] = (real)b1->v[k];
}

static void net_write(FILE *f, const Net *net, const char *prefix) {
    char name[64];
    int d0[2] = {net->I, net->H}, d1[2] = {net->H, net->O};
    snprintf(name, sizeof name, "%sweight_0", prefix); write_arr(f, name, 2, d0, net->w0, NULL, 0);
    snprintf(name, sizeof name, "%sbias_0", prefix); write_arr(f, name, 1, &net->H, net->b0, NULL, 0);
    snprintf(name, sizeof name, "%sweight_1", prefix); write_arr(f, name, 2, d1, net->w1, NULL, OP);
    snprintf(name, sizeof name, "%sbias_1", prefix); write_arr(f, name, 1, &net->O, net->b1, NULL, 0);
}

static uint64_t *encode_all(const Arr *x, int n, int I) {
    uint64_t *masks = malloc(sizeof(uint64_t) * (size_t)n * T);
    real row[MAXI];
    for (int s = 0; s < n; s++) {
        for (int i = 0; i < I; i++) row[i] = (real)x->v[(size_t)s * I + i];
        encode(row, I, masks + (size_t)s * T);
    }
    return masks;
}

/* ------------------------------------------------------------ commands */
static void cmd_run(const char *in_path, const char *out_path) {
    Arrs as;
    parse_text(in_path, &as);
    Net net;
    net_load(&net, &as, "");
    Arr *xt = get(&as, "x_train"), *yt = get(&as, "y_train"), *xv = get(&as, "x_val");
    Arr *order = get(&as, "epoch_order");
    const int ntrain = xt->dims[0], nval = xv->dims[0], I = net.I;
    const int epochs = order->dims[0], per = order->dims[1];
    uint64_t *mt = encode_all(xt, ntrain, I), *mv = encode_all(xv, nval, I);
    int *labels = malloc(sizeof(int) * ntrain), *idx = malloc(sizeof(int) * per);
    for (int s = 0; s < ntrain; s++) labels[s] = (int)yt->v[s];
    pool_start();
    for (int e = 0; e < epochs; e++) {
        for (int s = 0; s < per; s++) idx[s] = (int)order->v[(size_t)e * per + s];
        for (int start = 0; start < per; start += BATCH) {
            int n = per - start < BATCH ? per - start : BATCH;
            train_batch(&net, idx + start, n, mt, labels, 0);
        }
    }
    pool_stop();
    int *counts = malloc(sizeof(int) * nval * net.O), *pred = malloc(sizeof(int) * nval);
    spike_counts(&net, mv, nval, counts);
    for (int s = 0; s < nval; s++) {
        int best = 0;
        for (int k = 1; k < net.O; k++)
            if (counts[s * net.O + k] > counts[s * net.O + best]) best = k;
        pred[s] = best;
    }
    FILE *f = fopen(out_path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_path); exit(1); }
    net_write(f, &net, "");
    write_arr(f, "predictions", 1, &nval, NULL, pred, 0);
    fclose(f);
}

/* Four steps of one IF pair and one eligibility trace, forward in time as in the math notes. */
static void check_eligibility(Arrs *as, FILE *f) {
    Arr *pre = get(as, "pre"), *err = get(as, "error"), *chg = get(as, "charge");
    const int steps = pre->dims[0], nin = pre->dims[1], nout = chg->dims[1];
    real v[OP] = {0}, volt[MAXI + 1][OP] = {{0}}, trace[MAXI + 1][OP] = {{0}}, grad[MAXI + 1][OP] = {{0}};
    int *spk = malloc(sizeof(int) * steps * nout);
    real *vout = malloc(sizeof(real) * steps * nout), *el = malloc(sizeof(real) * steps * (nin + 1) * nout);
    for (int t = 0; t < steps; t++) {
        real g[OP];
        for (int j = 0; j < nout; j++) {
            real u = v[j] + (real)chg->v[t * nout + j];
            int s = u >= 1.0f;
            v[j] = u - (s ? 1.0f : 0.0f);
            g[j] = slope(u);
            spk[t * nout + j] = s;
            vout[t * nout + j] = v[j];
        }
        for (int i = 0; i <= nin; i++) {
            real a = i < nin ? (real)pre->v[t * nin + i] : 1.0f;
            for (int j = 0; j < nout; j++) {
                volt[i][j] += a;
                real k = volt[i][j] * g[j];
                volt[i][j] -= k;
                trace[i][j] += ALPHA * (k - trace[i][j]);
                grad[i][j] -= (real)err->v[t * nout + j] * trace[i][j];
                el[(t * (nin + 1) + i) * nout + j] = trace[i][j];
            }
        }
    }
    real gs[(MAXI + 1) * OP];
    for (int i = 0; i <= nin; i++)
        for (int j = 0; j < nout; j++) gs[i * nout + j] = grad[i][j];
    int d2[2] = {steps, nout}, d3[3] = {steps, nin + 1, nout}, dg[2] = {nin + 1, nout};
    write_arr(f, "spikes", 2, d2, NULL, spk, 0);
    write_arr(f, "voltage", 2, d2, vout, NULL, 0);
    write_arr(f, "eligibility", 3, d3, el, NULL, 0);
    write_arr(f, "gradient_sum", 2, dg, gs, NULL, 0);
}

static void cmd_check(const char *in_path, const char *out_path) {
    Arrs as;
    parse_text(in_path, &as);
    FILE *f = fopen(out_path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", out_path); exit(1); }
    check_eligibility(&as, f);

    /* One SGD step of the small network on three samples, then free inference. */
    Net net;
    net_load(&net, &as, "");
    Arr *x = get(&as, "small_x"), *y = get(&as, "small_y");
    const int n = x->dims[0];
    uint64_t *masks = encode_all(x, n, net.I);
    int labels[BATCH], idx[BATCH];
    for (int s = 0; s < n; s++) { labels[s] = (int)y->v[s]; idx[s] = s; }
    pool_start();
    double energy = train_batch(&net, idx, n, masks, labels, 1);
    pool_stop();
    real e = (real)energy;
    write_arr(f, "small_energy", 0, NULL, &e, NULL, 0);
    net_write(f, &net, "updated_");
    int *counts = malloc(sizeof(int) * n * net.O), dc[2] = {n, net.O};
    spike_counts(&net, masks, n, counts);
    write_arr(f, "small_counts", 2, dc, NULL, counts, 0);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: pcsnn run|check IN.txt OUT.txt\n"); return 2; }
    ALPHA = (real)(1.0 - exp(-0.5));
    if (!strcmp(argv[1], "run")) cmd_run(argv[2], argv[3]);
    else if (!strcmp(argv[1], "check")) cmd_check(argv[2], argv[3]);
    else { fprintf(stderr, "unknown command %s\n", argv[1]); return 2; }
    return 0;
}
