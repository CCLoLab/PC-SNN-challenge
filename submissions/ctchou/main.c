/* Causal PC-SNN for the 12/3 speed contest: closed-form eligibility.
 *
 * The formulas are the ones in causal_pc.py and docs/causal_pc_math.md. The
 * gradient is the same quantity to machine precision, but the per-synapse
 * eligibility tensor never exists:
 *
 *   1. The eligibility recursion is separable. Its additive term carries only
 *      the presynaptic index and its multiplier only the postsynaptic one, so
 *      w_ij is a sum of outer products. Pushing the error's low-pass through
 *      the two sums collapses the (i, j) coupling into
 *
 *          E_j(t) = e_j(t) + (1-ALPHA) * E_j(t+1)
 *          h_j(t) = ALPHA * g_j(t) * E_j(t) + (1 - g_j(t)) * h_j(t+1)
 *          G_ij   = -sum_t a_i(t) * h_j(t)
 *
 *      Two (n_out,) recursions and one outer-product accumulation replace the
 *      (batch, n_in+1, n_out) tensor and its six passes per step. Written
 *      this way there is no cumulative product, so nothing overflows: the
 *      backward multiplier stays in [0.5, 1).
 *   2. Input spikes are encoded once per run and reused by all 100 epochs:
 *      the encoder only ever sees x, so its 32-step pattern never changes.
 *      Stored as one 64-bit mask per (sample, step).
 *   3. Spikes are binary, so both the forward sums and the gradient's outer
 *      product are gathers of rows instead of multiply-accumulates. Dropping
 *      the zero terms is exact.
 *   4. Inputs of one sample whose spike trains are identical (equal pixels)
 *      are handled as one class: their weight rows are summed once per
 *      batch for the forward pass, and their common gradient term is summed
 *      once and then added to each member. 314 row updates per sample
 *      become 149, each way. See Spikes.
 *   5. float32 for the dynamics and for one sample's gradient, float64 for
 *      the gradient summed over samples, which keeps the result the same at
 *      any thread count.
 *   6. A batch's samples are independent, so they run across all cores,
 *      handed out one at a time, and the per-thread gradients are summed in
 *      parallel. All 1,700 batches share one parallel region with two
 *      barriers each; a waiting thread spins for 10 us, then sleeps. The
 *      per-thread partial sums are never cleared: each thread records the
 *      rows it wrote, and the sum skips the rest.
 *   7. The step loop has no data-dependent branches. A spike threshold
 *      written `u >= 1 ? 1 : 0` compiled to a conditional jump, and random
 *      spikes made those mispredict constantly. With -fno-trapping-math
 *      (build.sh) the compiler turns them into vector blends, and
 *      `#pragma omp simd` lets it vectorise the loops that also sum the
 *      energy; the spike mask is built without a branch too. Together these
 *      nearly halved the training time. The trained weights are
 *      bit-identical; only the logged energy is summed in another order.
 *   8. Every loop is vectorised, which GCC 11 needed help with: the output
 *      layer is padded from 10 to 12 units, short loops are marked
 *      `#pragma omp simd`, the spike masks are built in 32-bit lanes, and the
 *      teacher signal is picked outside its loop (see OUT_PAD, SIMD). This
 *      cut the instructions per run by a third on the Orin.
 *   9. The neurons' state and each step's temporaries are local arrays, so
 *      the compiler keeps them out of memory round trips, and every heap
 *      buffer is 64-byte aligned: with plain malloc, shifting the heap by
 *      2000 bytes made training 49% slower.
 *  10. The input parser takes a fast path that is exact for short decimals
 *      and reads lines in parallel; encoding, inference and formatting the
 *      output run in parallel too.
 *  11. The PC energy is summed only in the last batch, the one the check
 *      reports; the other 1,699 batches skip it.
 *
 * Both commands go through the same train_run(); the check's four-step
 * probe and training share the recursion in elig_accumulate():
 *
 *     pcsnn check CHECK.txt CHECK_OUT.txt
 *     pcsnn run   INPUTS.txt RESULT.txt
 */
/* strtok_r needs this declared before the headers; -fopenmp happens to
 * define _REENTRANT, but the build must not depend on that. */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE /* and syscall(), for the futex */

#include <limits.h>
#include <linux/futex.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* Phase timings to stderr, for tuning only; the submitted binary omits them. */
#ifdef PCSNN_TIMING
static double phase_mark;
#define PHASE_START() (phase_mark = seconds())
#define PHASE(label) do { \
    double t = seconds(); \
    fprintf(stderr, "  %-12s %8.1f ms\n", label, (t - phase_mark) * 1000); \
    phase_mark = t; \
} while (0)
#else
#define PHASE_START() ((void)0)
#define PHASE(label) ((void)0)
#endif

#ifdef PCSNN_DOUBLE
typedef double real;
#define ABS fabs
#else
typedef float real;
#define ABS fabsf
#endif

#define STEPS 32
#define THRESHOLD ((real)1)
#define INPUT_GAIN ((real)0.5)
#define TEACHER_EVERY 4
#define FEEDBACK_GAIN ((real)8)
#define FEEDBACK_LEAK ((real)0.25)
#define FEEDBACK_CLIP ((real)0.5)
#define BATCH_SIZE 64
#define EPOCHS 100
#define LEARNING_RATE 1.0
#define MAX_WIDTH 64 /* widest layer the register-resident locals allow */

/* `#pragma omp simd` on a short loop. GCC 11 otherwise unrolls loops of a
 * dozen iterations completely before its loop vectoriser runs, and the
 * straight-line code left behind did not vectorise: every loop over the 12
 * output units ran one scalar float at a time. Marked this way the loop is
 * vectorised as a loop. */
#ifdef _OPENMP
#define SIMD _Pragma("omp simd")
#else
#define SIMD
#endif

/* ALPHA = 1 - exp(-1/2), as a double literal so every precision agrees. */
static const double ALPHA_D = 0.39346934028736658;

/* ---------------------------------------------------------------- text I/O */

typedef struct {
    char name[64];
    int ndim;
    long dim[4];
    long count;
    double *data;
} Array;

typedef struct {
    Array *item;
    int n;
} Bundle;

static void die(const char *message) {
    fprintf(stderr, "pcsnn: %s\n", message);
    exit(1);
}

/* Every buffer starts on a cache line. With malloc's 16-byte alignment the
 * step loop's vector loads and stores straddled lines depending on where the
 * heap happened to put each array: one extra 2000-byte allocation before the
 * work buffers made training 49% slower. Aligned, it no longer moves. */
static void *xalloc(size_t bytes) {
    size_t size = (bytes + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, size ? size : 64);
    if (!p) die("out of memory");
    return p;
}

/* Values of a named array, or NULL when the bundle has no such name. */
static const Array *find(const Bundle *bundle, const char *name) {
    for (int i = 0; i < bundle->n; i++)
        if (!strcmp(bundle->item[i].name, name)) return &bundle->item[i];
    return NULL;
}

static const Array *need(const Bundle *bundle, const char *name) {
    const Array *a = find(bundle, name);
    if (!a) {
        fprintf(stderr, "pcsnn: input has no array named '%s'\n", name);
        exit(1);
    }
    return a;
}

/* strtod is correctly rounded but slow, and the inputs hold 200,000 numbers.
 * Nearly all are short decimals (pixels are k/16, the rest are integers), and
 * for those a single IEEE division of the integer mantissa, exact below 2^53,
 * by a power of ten, exact up to 1e22, is already the correctly rounded value:
 * the same double strtod returns (Clinger's fast path). Anything longer, such
 * as the 17-digit weights, goes to strtod. */
static double parse_number(const char *p, char **end) {
    static const double pow10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                                   1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const char *q = p;
    while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
    int negative = 0;
    if (*q == '-' || *q == '+') negative = *q++ == '-';
    uint64_t mantissa = 0;
    int digits = 0, scale = 0, any = 0;
    for (; *q >= '0' && *q <= '9'; q++, any = 1) {
        if (digits >= 18) return strtod(p, end);
        mantissa = mantissa * 10 + (uint64_t)(*q - '0');
        digits += mantissa != 0;
    }
    if (*q == '.') {
        for (q++; *q >= '0' && *q <= '9'; q++, any = 1) {
            if (digits >= 18) return strtod(p, end);
            mantissa = mantissa * 10 + (uint64_t)(*q - '0');
            digits += mantissa != 0;
            scale--;
        }
    }
    if (!any) return strtod(p, end);
    if (*q == 'e' || *q == 'E') {
        const char *r = q + 1;
        int exp_negative = 0, exponent = 0, exp_digits = 0;
        if (*r == '-' || *r == '+') exp_negative = *r++ == '-';
        for (; *r >= '0' && *r <= '9' && exponent < 10000; r++, exp_digits++)
            exponent = exponent * 10 + (*r - '0');
        if (!exp_digits) return strtod(p, end);
        scale += exp_negative ? -exponent : exponent;
        q = r;
    }
    if (digits > 15 || scale < -22 || scale > 22) return strtod(p, end);
    double v = (double)mantissa;
    v = scale < 0 ? v / pow10[-scale] : v * pow10[scale];
    *end = (char *)q;
    return negative ? -v : v;
}

/* Fill `a` from a header line "name dim1 dim2 ..." running from p to eol. */
static void parse_header(Array *a, const char *p, const char *eol) {
    char header[256];
    long len = eol - p;
    if (len >= (long)sizeof header) die("header line too long");
    memcpy(header, p, (size_t)len);
    header[len] = '\0';
    char *save = NULL, *token = strtok_r(header, " \t\r\n", &save);
    if (!token) die("empty header line");
    snprintf(a->name, sizeof a->name, "%s", token);
    a->ndim = 0;
    a->count = 1;
    while ((token = strtok_r(NULL, " \t\r\n", &save))) {
        if (a->ndim == 4) die("too many dimensions");
        a->dim[a->ndim++] = strtol(token, NULL, 10);
        a->count *= a->dim[a->ndim - 1];
    }
    a->data = xalloc((size_t)a->count * sizeof(double));
}

/* The general reader: values are whitespace separated and free to span
 * lines, so it has to go token by token. */
static Bundle parse_serial(char *text) {
    Bundle bundle = {xalloc(64 * sizeof(Array)), 0};
    char *p = text;
    while (1) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        if (bundle.n == 64) die("too many arrays");
        Array *a = &bundle.item[bundle.n++];
        char *eol = strchr(p, '\n');
        if (!eol) eol = p + strlen(p);
        parse_header(a, p, eol);
        p = *eol ? eol + 1 : eol;
        for (long k = 0; k < a->count; k++) {
            char *end;
            a->data[k] = parse_number(p, &end);
            if (end == p) die("not enough values for an array");
            p = end;
        }
    }
    return bundle;
}

static int is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

/* Read the contest's plain-text format: a header line "name dim1 dim2 ...",
 * then that many values. The writer puts one row per line, which makes the
 * lines independent: count each line's values in parallel, walk the counts
 * to learn which array and offset each line fills, then parse the lines in
 * parallel. A file where some line holds values of two arrays, or anything
 * this path cannot read, goes to the general reader instead. */
static Bundle read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open input");
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = xalloc((size_t)size + 1);
    if (fread(text, 1, (size_t)size, f) != (size_t)size) die("short read");
    text[size] = '\0';
    fclose(f);

    long n_lines = 0, cap = 4096;
    long *start = xalloc((size_t)(cap + 1) * sizeof(long));
    for (const char *p = text; p < text + size;) {
        if (n_lines == cap) {
            long *grown = xalloc((size_t)(2 * cap + 1) * sizeof(long));
            memcpy(grown, start, (size_t)cap * sizeof(long));
            free(start);
            start = grown;
            cap *= 2;
        }
        start[n_lines++] = p - text;
        const char *nl = memchr(p, '\n', (size_t)(text + size - p));
        p = nl ? nl + 1 : text + size;
    }
    start[n_lines] = size;

    long *tokens = xalloc((size_t)n_lines * sizeof(long));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long l = 0; l < n_lines; l++) {
        long count = 0;
        for (long k = start[l]; k < start[l + 1]; k++)
            count += !is_space(text[k]) && (k == start[l] || is_space(text[k - 1]));
        tokens[l] = count;
    }

    /* which array each line fills (-1 for headers and blank lines), and from
     * which value on */
    Bundle bundle = {xalloc(64 * sizeof(Array)), 0};
    int *which = xalloc((size_t)n_lines * sizeof(int));
    long *offset = xalloc((size_t)n_lines * sizeof(long));
    int lines_ok = 1;
    for (long l = 0; l < n_lines && lines_ok;) {
        which[l] = -1;
        if (!tokens[l]) { l++; continue; }
        if (bundle.n == 64) die("too many arrays");
        Array *a = &bundle.item[bundle.n++];
        parse_header(a, text + start[l], text + start[l + 1]);
        l++;
        for (long filled = 0; filled < a->count; l++) {
            if (l == n_lines) die("not enough values for an array");
            which[l] = -1;
            if (!tokens[l]) continue;
            if (filled + tokens[l] > a->count) { lines_ok = 0; break; }
            which[l] = bundle.n - 1;
            offset[l] = filled;
            filled += tokens[l];
        }
    }
    if (lines_ok) {
        int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(|:bad)
#endif
        for (long l = 0; l < n_lines; l++) {
            if (which[l] < 0) continue;
            double *dst = bundle.item[which[l]].data + offset[l];
            char *p = text + start[l];
            for (long k = 0; k < tokens[l]; k++) {
                char *end;
                dst[k] = parse_number(p, &end);
                bad |= end == p;
                p = end;
            }
        }
        lines_ok = !bad;
    }
    if (!lines_ok) {
        for (int i = 0; i < bundle.n; i++) free(bundle.item[i].data);
        free(bundle.item);
        bundle = parse_serial(text);
    }
    free(which);
    free(offset);
    free(tokens);
    free(start);
    free(text);
    return bundle;
}

typedef struct {
    const char *name;
    int ndim;
    long dim[3];
    const double *data;
    int integer; /* write without a decimal point, so the loader sees int64 */
} Out;

/* Floats always carry an exponent: the loader turns an all-integer block into
 * int64, which must only happen for the fields that really are integers.
 * 17 digits, so every value reads back as exactly the double it was. Each
 * value is formatted into its own 32-byte slot in parallel -- printf of a
 * 17-digit float is slow -- and the slots are joined in order. */
#define SLOT 32
static void write_text(const char *path, const Out *out, int n) {
    FILE *f = fopen(path, "w");
    if (!f) die("cannot open output");
    for (int i = 0; i < n; i++) {
        fprintf(f, "%s", out[i].name);
        long count = 1, last = 1;
        for (int d = 0; d < out[i].ndim; d++) {
            fprintf(f, " %ld", out[i].dim[d]);
            count *= out[i].dim[d];
            last = out[i].dim[d];
        }
        fputc('\n', f);
        char *slots = xalloc((size_t)count * SLOT);
        int *len = xalloc((size_t)count * sizeof(int));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (count > 256)
#endif
        for (long k = 0; k < count; k++) {
            char *slot = slots + k * SLOT;
            int m = out[i].integer ? snprintf(slot, SLOT - 1, "%lld", (long long)llround(out[i].data[k]))
                                   : snprintf(slot, SLOT - 1, "%.17e", out[i].data[k]);
            slot[m] = (k % last == last - 1) ? '\n' : ' ';
            len[k] = m + 1;
        }
        char *joined = xalloc((size_t)count * SLOT);
        long used = 0;
        for (long k = 0; k < count; k++) {
            memcpy(joined + used, slots + k * SLOT, (size_t)len[k]);
            used += len[k];
        }
        fwrite(joined, 1, (size_t)used, f);
        free(joined);
        free(len);
        free(slots);
    }
    fclose(f);
}

/* ------------------------------------------------------------- the network */

/* The output layer is stored padded to a multiple of 4 units (12 for the
 * contest's 10). GCC 11 left every loop over 10 outputs scalar -- the forward
 * gather, the output neurons and the gradient rows -- and with 12 they
 * vectorise. The padding units have zero weights, bias and target, so they
 * never fire, their error stays 0 and so do their gradients and their part of
 * the feedback: the 10 real outputs compute exactly what they did unpadded. */
#define OUT_PAD 4

typedef struct {
    long n_in, n_hid, n_out; /* n_out is the padded width */
    long n_label;            /* the real output units, n_label <= n_out */
    real *w0, *b0, *w1, *b1; /* w0 is (n_in, n_hid), w1 is (n_hid, n_out) */
    real *w1t;               /* (n_out, n_hid), refreshed after every update */
} Net;

/* The feedback message is (output_error * slope) @ W1^T. Holding W1 also
 * transposed makes that a sum of contiguous axpy over the output index,
 * in the same order as the dot product it replaces, instead of one
 * horizontal reduction per hidden neuron. */
static void net_transpose(Net *net) {
    for (long h = 0; h < net->n_hid; h++)
        for (long o = 0; o < net->n_out; o++)
            net->w1t[o * net->n_hid + h] = net->w1[h * net->n_out + o];
}

static real surrogate(real u) {
    real d = (real)1 + (real)2 * ABS(u - THRESHOLD);
    return (real)0.5 / (d * d);
}

/* One step of one layer's eligibility, the recursion of causal_pc.Eligibility:
 *
 *     v    += pre                     (pre has n_rows entries; the last is 1)
 *     s     = v * slope
 *     v    -= s
 *     trace += ALPHA * (s - trace)
 *     grad -= error * trace
 *
 * All four lines run in one pass, so v and trace are read and written once.
 * train_batch() and the check's four-step probe both call this. */
static void elig_step(real *restrict v, real *restrict trace, double *restrict grad,
                      const real *restrict pre, const real *restrict slope,
                      const real *restrict error, long n_rows, long n_out) {
    const real alpha = (real)ALPHA_D;
    for (long i = 0; i < n_rows; i++) {
        real add = pre[i];
        real *restrict vi = v + i * n_out;
        real *restrict ti = trace + i * n_out;
        double *restrict gi = grad + i * n_out;
        for (long j = 0; j < n_out; j++) {
            real raised = vi[j] + add;
            real s = raised * slope[j];
            vi[j] = raised - s;
            real t = ti[j] + alpha * (s - ti[j]);
            ti[j] = t;
            gi[j] -= (double)error[j] * (double)t;
        }
    }
}

/* The closed form's backward recursion, fused with the gradient's outer
 * product. For one layer of one sample, running t from T-1 down to 0:
 *
 *     E_j(t) = error_j(t) + (1 - ALPHA) * E_j(t+1)
 *     h_j(t) = ALPHA * slope_j(t) * E_j(t) + (1 - slope_j(t)) * h_j(t+1)
 *     grad_ij -= sum_t pre_i(t) * h_j(t)
 *
 * with E_j(T) = h_j(T) = 0. h is consumed as it is produced, so the (T, n)
 * message array never exists either -- and that turns out to be the whole
 * point. Walking the outer product presynaptic-major instead would touch each
 * row of grad once rather than once per firing step (measured 32.8 row
 * updates per sample against 313.9 for the input layer, a 9.6x reduction),
 * but it needs h stored for all T steps and then read back in scattered step
 * order. Tried: 9% slower end to end, interleaved A/B over 15 runs. Keeping h
 * in registers beats cutting the row updates, so this stays time-major. `bits` gives the presynaptic spikes as
 * one mask per step, which is how training calls it; the check's four-step
 * probe passes `dense` instead, its presynaptic values being arbitrary rather
 * than binary. The recursion itself is shared. The bias is row n_rows-1,
 * whose presynaptic value is always 1. */
static inline __attribute__((always_inline))
void elig_accumulate_body(real *restrict grad, const uint64_t *restrict bits,
                          const real *restrict dense, const real *restrict slope,
                          const real *restrict error, long T, long n_rows, long n,
                          real *restrict E, real *restrict h) {
    const real alpha = (real)ALPHA_D, one_minus = (real)(1.0 - ALPHA_D);
    for (long j = 0; j < n; j++) { E[j] = 0; h[j] = 0; }
    real *restrict bias = grad + (n_rows - 1) * n;
    for (long t = T - 1; t >= 0; t--) {
        const real *restrict sl = slope + t * n;
        const real *restrict er = error + t * n;
        SIMD
        for (long j = 0; j < n; j++) {
            real ej = er[j] + one_minus * E[j];
            real hj = alpha * sl[j] * ej + ((real)1 - sl[j]) * h[j];
            E[j] = ej;
            h[j] = hj;
        }
        if (bits) {
            for (uint64_t m = bits[t]; m; m &= m - 1) {
                real *restrict g = grad + (long)__builtin_ctzll(m) * n;
                SIMD
                for (long j = 0; j < n; j++) g[j] -= h[j];
            }
            SIMD
            for (long j = 0; j < n; j++) bias[j] -= h[j];
        } else {
            const real *restrict pre = dense + t * n_rows;
            for (long i = 0; i < n_rows; i++) {
                real a = pre[i];
                if (a == 0) continue;
                real *restrict g = grad + i * n;
                for (long j = 0; j < n; j++) g[j] -= a * h[j];
            }
        }
    }
}

/* The layer sizes are known for the contest geometry but not for the check's
 * 3-2-2 network, so the body above is instantiated once with the sizes folded
 * in as constants and once generically. Same source, same formulas; only the
 * loop bounds differ, which lets the compiler unroll and vectorise the inner
 * loops without a runtime trip count. Worth about 15%. */
static void elig_accumulate(real *restrict grad, const uint64_t *restrict bits,
                            const real *restrict dense, const real *restrict slope,
                            const real *restrict error, long T, long n_rows, long n,
                            real *restrict E, real *restrict h) {
    if (n == 32 && n_rows == 65)
        elig_accumulate_body(grad, bits, dense, slope, error, T, 65, 32, E, h);
    else if (n == 12 && n_rows == 33)
        elig_accumulate_body(grad, bits, dense, slope, error, T, 33, 12, E, h);
    else
        elig_accumulate_body(grad, bits, dense, slope, error, T, n_rows, n, E, h);
}

/* How many samples advance through the 32 steps together. The idea was that
 * one sample's steps form a single dependency chain (voltage -> spikes ->
 * error -> feedback -> next step) and that interleaving independent samples
 * would fill the pipeline. Measured on x86 it does not: 1 lane is fastest and
 * 8 or more lanes lose ground to cache pressure, so each step evidently has
 * enough internal parallelism already. Re-measured on the Orin once the
 * loops were vectorised: 2 lanes 13% slower. Kept as a knob: -DLANES=n. */
#ifndef LANES
#define LANES 1
#endif

/* A set of samples' input spikes, encoded once per run. Within one sample,
 * inputs whose 32-step spike trains are identical form a class: the encoder
 * is a deterministic IF neuron, so equal pixels give equal trains, and the
 * contest's pixels take only 17 values. Every step's forward sum and every
 * term of the input layer's gradient treat a class's members alike, so both
 * work per class instead of per input: 13.4 classes for 32.8 firing inputs
 * per sample, and 116 class-row updates plus 33 to hand the gradient to the
 * members, against 314 row updates. */
typedef struct {
    uint64_t *masks;  /* (n, STEPS): bit i set when input i fires */
    uint64_t *cmasks; /* (n, STEPS): bit c set when class c fires */
    uint8_t *members; /* (n, 64): firing inputs, grouped by class */
    uint8_t *start;   /* (n, 65): class c is members[start[c] .. start[c+1]) */
    uint8_t *n_class; /* (n) */
} Spikes;

/* Per-thread buffers, sized for the largest layer they will see. The
 * neurons' own state is not here but in local arrays (train_lanes_body). */
typedef struct {
    real *s0, *e0, *s1, *e1; /* per lane, per step: slopes and low-passed errors */
    real *Ebuf, *hbuf;       /* scratch for one lane's backward recursion */
    uint64_t *hbits;         /* per lane, per step: hidden spikes as a mask */
    real *wclass;            /* per lane: W0 rows summed over each input class */
    real *acc0, *acc1;       /* one sample's gradients: per input class, per hidden unit */
    /* Summed over this thread's samples of the batch. float64 here is not
     * about gradient accuracy -- float32 is accurate enough -- but about
     * determinism: with float32 partials the cross-thread reduction order
     * perturbs the gradient by ~1e-7, which flips enough `u >= 1` spike
     * comparisons over 1,700 updates to move the final accuracy (measured
     * 334-343 / 360 depending on the thread count). In float64 the
     * perturbation is ~1e-16 and the run is bit-identical at any thread
     * count, and on x86 and the Orin alike: a steady 337/360. One sample's
     * own gradient is summed in float32 first (acc0, acc1): that sum does
     * not depend on the thread, so determinism holds. */
    double *g0, *g1;
    /* Which rows of g0 and g1 this thread has written in this batch: the
     * buffers are never cleared. A row's first write stores, later ones add,
     * and the cross-thread sum skips rows a thread did not write. Clearing
     * them instead cost 4 us per batch on the Orin, because the other cores
     * had just read them for the sum and every line had to be claimed back. */
    uint64_t wrote0, wrote1; /* input rows, hidden rows */
    int wrote_bias;          /* both bias rows (every sample writes them) */
    double *sum;             /* one row of the cross-thread gradient sum */
    double energy;
} Work;

static Work *work_new(long n_in, long n_hid, long n_out) {
    if (n_hid > MAX_WIDTH || n_out > MAX_WIDTH) die("this build assumes layers of at most 64 units");
    long wide = n_hid > n_out ? n_hid : n_out;
    Work *w = xalloc(sizeof *w);
    w->g0 = xalloc((size_t)(n_in + 1) * n_hid * sizeof(double));
    w->g1 = xalloc((size_t)(n_hid + 1) * n_out * sizeof(double));
    w->sum = xalloc((size_t)MAX_WIDTH * sizeof(double));
    w->s0 = xalloc((size_t)LANES * STEPS * n_hid * sizeof(real));
    w->e0 = xalloc((size_t)LANES * STEPS * n_hid * sizeof(real));
    w->s1 = xalloc((size_t)LANES * STEPS * n_out * sizeof(real));
    w->e1 = xalloc((size_t)LANES * STEPS * n_out * sizeof(real));
    w->Ebuf = xalloc((size_t)wide * sizeof(real));
    w->hbuf = xalloc((size_t)wide * sizeof(real));
    w->hbits = xalloc((size_t)LANES * STEPS * sizeof(uint64_t));
    w->wclass = xalloc((size_t)LANES * n_in * n_hid * sizeof(real));
    w->acc0 = xalloc((size_t)(n_in + 1) * n_hid * sizeof(real));
    w->acc1 = xalloc((size_t)(n_hid + 1) * n_out * sizeof(real));
    return w;
}

static void zero_real(real *p, long n) { memset(p, 0, (size_t)n * sizeof(real)); }

/* g = a for the row's first write in a batch, g += a after that */
static inline __attribute__((always_inline))
void row_add(double *restrict g, const real *restrict a, long n, int first) {
    if (first) {
        SIMD
        for (long j = 0; j < n; j++) g[j] = (double)a[j];
    } else {
        SIMD
        for (long j = 0; j < n; j++) g[j] += (double)a[j];
    }
}

/* Advance `lanes` independent samples through the 32 steps together, then run
 * each one's backward sweep. Gradients accumulate into w->g0 / w->g1, which
 * the caller reduces across threads. */
static inline __attribute__((always_inline))
void train_lanes_body(const Net *net, Work *w, const Spikes *sp,
                      const real *targets, const long *index, long lanes,
                      long n_hid, long n_out, long n_label, int with_energy) {
    const long n_in = net->n_in;
    const real alpha = (real)ALPHA_D;
    /* The neurons' state, and below each step's temporaries, are local
     * arrays rather than buffers in Work. Then the compiler knows nothing
     * else points at them, and stops writing values to memory only to read
     * them back on the step's critical path: the feedback re-read `escaled`
     * one float at a time right after storing it as vectors, and the output
     * charge went through memory once per firing hidden unit. 5% of the
     * training cycles on the Orin, bit-identical results. */
    real vp_s[LANES][MAX_WIDTH], vr_s[LANES][MAX_WIDTH], herr_s[LANES][MAX_WIDTH];
    real fb_s[LANES][MAX_WIDTH], vo_s[LANES][MAX_WIDTH], oerr_s[LANES][MAX_WIDTH];
    for (long l = 0; l < lanes; l++) {
        for (long h = 0; h < n_hid; h++) vp_s[l][h] = vr_s[l][h] = herr_s[l][h] = fb_s[l][h] = 0;
        for (long o = 0; o < n_out; o++) vo_s[l][o] = oerr_s[l][o] = 0;
    }
    double energy = 0;

    /* each class's summed weight row, from this batch's W0 */
    for (long l = 0; l < lanes; l++) {
        const uint8_t *members = sp->members + index[l] * 64;
        const uint8_t *start = sp->start + index[l] * 65;
        real *restrict wc = w->wclass + l * n_in * n_hid;
        for (long c = 0; c < sp->n_class[index[l]]; c++) {
            real *restrict dst = wc + c * n_hid;
            memcpy(dst, net->w0 + (long)members[start[c]] * n_hid, (size_t)n_hid * sizeof(real));
            for (long k = start[c] + 1; k < start[c + 1]; k++) {
                const real *restrict row = net->w0 + (long)members[k] * n_hid;
                for (long h = 0; h < n_hid; h++) dst[h] += row[h];
            }
        }
    }

    for (long t = 0; t < STEPS; t++) {
        for (long l = 0; l < lanes; l++) {
            uint64_t bits = sp->cmasks[index[l] * STEPS + t];
            const real *restrict wc = w->wclass + l * n_in * n_hid;

            /* hidden charge: the bias plus the class rows of the firing
             * inputs, two rows per iteration to break the accumulator chain */
            real charge[MAX_WIDTH];
            for (long h = 0; h < n_hid; h++) charge[h] = net->b0[h];
            for (uint64_t m = bits; m;) {
                long i0 = (long)__builtin_ctzll(m);
                m &= m - 1;
                const real *restrict r0 = wc + i0 * n_hid;
                if (!m) {
                    for (long h = 0; h < n_hid; h++) charge[h] += r0[h];
                    break;
                }
                long i1 = (long)__builtin_ctzll(m);
                m &= m - 1;
                const real *restrict r1 = wc + i1 * n_hid;
                for (long h = 0; h < n_hid; h++) charge[h] += r0[h] + r1[h];
            }

            /* prediction and representation neurons, then the hidden error */
            real *restrict vp = vp_s[l], *restrict vr = vr_s[l];
            real *restrict herr = herr_s[l], *restrict fb = fb_s[l];
            real hspk[MAX_WIDTH];
            real *restrict s0 = w->s0 + (l * STEPS + t) * n_hid;
            real *restrict e0 = w->e0 + (l * STEPS + t) * n_hid;
            real esum = 0;
            real pred[MAX_WIDTH];
            SIMD
            for (long h = 0; h < n_hid; h++) {
                real u = vp[h] + charge[h];
                real predicted = u >= THRESHOLD ? (real)1 : (real)0;
                vp[h] = u - THRESHOLD * predicted;
                s0[h] = surrogate(u);
                pred[h] = predicted;
            }
            /* omp simd permits reordering the energy sum, which otherwise
             * keeps the compiler from vectorising the loop; -fno-trapping-math
             * (build.sh) lets it turn the threshold tests into blends. */
#ifdef _OPENMP
#pragma omp simd reduction(+:esum)
#endif
            for (long h = 0; h < n_hid; h++) {
                real predicted = pred[h];
                real u = vr[h] + charge[h] + fb[h];
                real fired = u >= THRESHOLD ? (real)1 : (real)0;
                vr[h] = u - THRESHOLD * fired;
                hspk[h] = fired;

                real e = herr[h] + alpha * (fired - predicted - herr[h]);
                herr[h] = e;
                e0[h] = e;
                esum += e * e;
            }
            /* Branch-free: the spikes are random, so the old `if` mispredicted
             * constantly. This one loop was a sixth of the training time. In
             * 32-bit lanes it vectorises; with 64-bit ones GCC 11 left it as
             * a scalar compare per neuron. hspk is exactly 0 or 1. */
            uint32_t lo = 0, hi = 0;
            for (long h = 0; h < n_hid && h < 32; h++) lo += (uint32_t)hspk[h] << h;
            for (long h = 32; h < n_hid; h++) hi += (uint32_t)hspk[h] << (h - 32);
            uint64_t hbits = lo | (uint64_t)hi << 32;
            w->hbits[l * STEPS + t] = hbits;

            /* output neurons, teacher spike, output error */
            real ocharge[MAX_WIDTH];
            for (long o = 0; o < n_out; o++) ocharge[o] = net->b1[o];
            for (uint64_t m = hbits; m; m &= m - 1) {
                const real *restrict row = net->w1 + (long)__builtin_ctzll(m) * n_out;
                SIMD
                for (long o = 0; o < n_out; o++) ocharge[o] += row[o];
            }
            /* The teacher is chosen by pointer, outside the loop: with
             * `teaching ? target[o] : 0` inside, GCC split the loop in two on
             * `teaching` and left the copy that runs three steps in four
             * scalar, with a branch per output spike. */
            static const real no_teacher[MAX_WIDTH];
            const int teaching = (t % TEACHER_EVERY) == TEACHER_EVERY - 1;
            const real *restrict target = teaching ? targets + index[l] * n_out : no_teacher;
            real *restrict vo = vo_s[l], *restrict oerr = oerr_s[l];
            real escaled[MAX_WIDTH];
            real *restrict s1 = w->s1 + (l * STEPS + t) * n_out;
            real *restrict e1 = w->e1 + (l * STEPS + t) * n_out;
#ifdef _OPENMP
#pragma omp simd reduction(+:esum)
#endif
            for (long o = 0; o < n_out; o++) {
                real u = vo[o] + ocharge[o];
                real fired = u >= THRESHOLD ? (real)1 : (real)0;
                vo[o] = u - THRESHOLD * fired;
                real slope = surrogate(u);
                s1[o] = slope;

                real e = oerr[o] + alpha * (target[o] - fired - oerr[o]);
                oerr[o] = e;
                e1[o] = e;
                esum += e * e;
                escaled[o] = FEEDBACK_GAIN * e * slope;
            }
            energy += (double)esum;

            /* feedback for the next step, through the current W1 transpose */
            /* msg is a local array so it can live in registers across the
             * rows; started from the first row instead of from zero, which
             * rounds identically (c * r is exact-rounded either way).
             * escaled already carries FEEDBACK_GAIN, a power of two, so msg
             * comes out scaled, exactly as if it were multiplied after. */
            real msg[MAX_WIDTH];
            for (long h = 0; h < n_hid; h++) msg[h] = escaled[0] * net->w1t[h];
            for (long o = 1; o < n_label; o++) {
                real c = escaled[o];
                const real *restrict row = net->w1t + o * n_hid;
                for (long h = 0; h < n_hid; h++) msg[h] += c * row[h];
            }
            for (long h = 0; h < n_hid; h++) {
                real c = msg[h] - FEEDBACK_LEAK * herr[h];
                if (c > FEEDBACK_CLIP) c = FEEDBACK_CLIP;
                if (c < -FEEDBACK_CLIP) c = -FEEDBACK_CLIP;
                fb[h] = c;
            }
        }
    }
    if (with_energy) w->energy += 0.5 * energy;

    /* Each sample's gradient is summed over its 32 steps in float32, then
     * added once into this thread's float64 total. The per-sample sum does
     * not depend on which thread computes it, and a float64 sum of float32
     * values does not depend on their order, so the result is still the same
     * at any thread count. Half the vector work of summing every step in
     * float64. */
    for (long l = 0; l < lanes; l++) {
        const long s = index[l], nc = sp->n_class[s];

        /* the input layer per class, then each class's sum to its members */
        const uint8_t *members = sp->members + s * 64, *start = sp->start + s * 65;
        real *restrict acc0 = w->acc0;
        double *restrict g0 = w->g0;
        zero_real(acc0, nc * n_hid);
        zero_real(acc0 + n_in * n_hid, n_hid);
        elig_accumulate(acc0, sp->cmasks + s * STEPS, NULL,
                        w->s0 + l * STEPS * n_hid, w->e0 + l * STEPS * n_hid,
                        STEPS, n_in + 1, n_hid, w->Ebuf, w->hbuf);
        for (long c = 0; c < nc; c++)
            for (long k = start[c]; k < start[c + 1]; k++) {
                const uint64_t bit = (uint64_t)1 << members[k];
                row_add(g0 + (long)members[k] * n_hid, acc0 + c * n_hid, n_hid, !(w->wrote0 & bit));
                w->wrote0 |= bit;
            }
        row_add(g0 + n_in * n_hid, acc0 + n_in * n_hid, n_hid, !w->wrote_bias);

        /* the output layer: only rows of hidden units that fired */
        uint64_t fired = 0;
        for (long t = 0; t < STEPS; t++) fired |= w->hbits[l * STEPS + t];
        real *restrict acc1 = w->acc1;
        double *restrict g1 = w->g1;
        for (uint64_t m = fired; m; m &= m - 1)
            zero_real(acc1 + (long)__builtin_ctzll(m) * n_out, n_out);
        zero_real(acc1 + n_hid * n_out, n_out);
        elig_accumulate(acc1, w->hbits + l * STEPS, NULL,
                        w->s1 + l * STEPS * n_out, w->e1 + l * STEPS * n_out,
                        STEPS, n_hid + 1, n_out, w->Ebuf, w->hbuf);
        for (uint64_t m = fired; m; m &= m - 1) {
            const long row = (long)__builtin_ctzll(m) * n_out;
            row_add(g1 + row, acc1 + row, n_out, !(w->wrote1 & (m & -m)));
        }
        w->wrote1 |= fired;
        row_add(g1 + n_hid * n_out, acc1 + n_hid * n_out, n_out, !w->wrote_bias);
        w->wrote_bias = 1;
    }
}

/* The PC energy is only ever reported for a run's last batch, so the other
 * 1,699 batches skip summing it; with_energy is a constant in each copy, and
 * the copy without it has no energy arithmetic at all. */
static void train_lanes(const Net *net, Work *w, const Spikes *sp, const real *targets,
                        const long *index, long lanes, int with_energy) {
    if (net->n_hid == 32 && net->n_out == 12 && net->n_label == 10) {
        if (with_energy)
            train_lanes_body(net, w, sp, targets, index, lanes, 32, 12, 10, 1);
        else
            train_lanes_body(net, w, sp, targets, index, lanes, 32, 12, 10, 0);
    } else {
        train_lanes_body(net, w, sp, targets, index, lanes, net->n_hid, net->n_out,
                         net->n_label, 1);
    }
}

/* out = sum over threads k = 0, 1, ... of row r of works[k]->g1 if `second`,
 * else of g0, over the threads that wrote that row (see Work: a row a thread
 * did not write holds stale data, and counts as zero). Each thread's row is
 * one contiguous vectorised add, and the threads are added in order 0, 1, 2,
 * ... Returns how many threads wrote it. */
static long sum_row(double *restrict out, Work *const *works, int threads, int second,
                    long r, long bias_row, long width) {
    long found = 0;
    for (int k = 0; k < threads; k++) {
        const Work *w = works[k];
        if (r == bias_row ? !w->wrote_bias : !(((second ? w->wrote1 : w->wrote0) >> r) & 1))
            continue;
        const double *restrict g = (second ? w->g1 : w->g0) + r * width;
        if (found++) {
            for (long i = 0; i < width; i++) out[i] += g[i];
        } else {
            for (long i = 0; i < width; i++) out[i] = g[i];
        }
    }
    return found;
}

/* ------------------------------------------------------------ the barrier */

/* How long a thread at the barrier spins before it sleeps. Spinning wakes
 * within a microsecond of the last arrival; sleeping costs about 10 us per
 * barrier on the Orin, twice per batch -- a tenth of the run. But a thread
 * that never sleeps keeps its core when something else needs it, and then
 * the whole team waits for the thread that lost its core. Most waits on an
 * idle machine end within this bound, so they spin; a longer one usually
 * means another process has a core, so it sleeps. Measured on the Orin,
 * median ms, idle / with a nice-19 process busy on one core: libgomp
 * passive 331 / 481, spin 10 us 315 / 434, 20 us 311 / 469, 30 us
 * 317 / 502, 200 us 322 / 1086. */
#ifndef SPIN_US
#define SPIN_US 10
#endif

typedef struct {
    _Alignas(64) atomic_uint arrived;
    _Alignas(64) atomic_uint phase; /* the futex word */
    _Alignas(64) atomic_uint sleeping;
    unsigned threads;
} Barrier;

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

/* The last thread to arrive opens the next phase and wakes any sleepers.
 * `sleeping` is raised before a waiter rechecks the phase and read after
 * the phase moves, both sequentially consistent, so either the waiter sees
 * the new phase or the opener sees the sleeper: no wakeup is lost. */
static void barrier_wait(Barrier *b) {
    const unsigned phase = atomic_load_explicit(&b->phase, memory_order_acquire);
    if (atomic_fetch_add_explicit(&b->arrived, 1, memory_order_acq_rel) + 1 == b->threads) {
        atomic_store_explicit(&b->arrived, 0, memory_order_relaxed);
        atomic_store_explicit(&b->phase, phase + 1, memory_order_seq_cst);
        if (atomic_load_explicit(&b->sleeping, memory_order_seq_cst))
            syscall(SYS_futex, &b->phase, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        return;
    }
    const double deadline = seconds() + SPIN_US * 1e-6;
    for (unsigned i = 1; atomic_load_explicit(&b->phase, memory_order_acquire) == phase; i++) {
        if (i % 64 == 0 && seconds() > deadline) {
            atomic_fetch_add_explicit(&b->sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&b->phase, memory_order_seq_cst) == phase)
                syscall(SYS_futex, &b->phase, FUTEX_WAIT_PRIVATE, phase, NULL, NULL, 0);
            atomic_fetch_sub_explicit(&b->sleeping, 1, memory_order_relaxed);
            return;
        }
        cpu_relax();
    }
}

/* All of training: `epochs` passes over `order` (n_order sample indices per
 * epoch), in batches of BATCH_SIZE, each a single SGD step at lr. Returns the
 * PC energy of the last batch, which is what the check reports.
 *
 * One parallel region covers every batch, so threads are not forked and
 * joined 1,700 times, and each batch costs exactly two barriers: one when
 * every sample's gradient is in, one when the weights are updated. Barriers
 * are where a thread the OS has descheduled holds everyone up, and with
 * threads that spin while they wait that can cascade: measured with one
 * low-priority process competing for one core, four barriers per batch plus
 * the fork and join made a run 60 times slower. Hence barrier_wait(), which
 * spins only briefly.
 *
 * Inside a batch the samples are handed out one at a time, and the
 * per-thread partials are summed in parallel, a block of rows per thread,
 * adding the threads in the same order 0, 1, 2, ... for every element so the
 * result does not depend on the thread count. The partials are never cleared:
 * each thread records which rows it wrote this batch (see Work). Whoever
 * updates an element of W1 also writes its transpose, so the feedback matrix
 * is current without another barrier. */
static double train_run(Net *net, Work **works, int threads, const Spikes *sp,
                        const real *targets, const long *order, long n_order,
                        long epochs, double lr) {
    const long n_in = net->n_in, n_hid = net->n_hid, n_out = net->n_out;
    double last_energy = 0;
    Barrier barrier = {0};
    barrier.threads = (unsigned)threads;
    atomic_long next_group = 0; /* hands out a batch's samples, one at a time */
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        Work *w = works[tid];
        long base = 0; /* next_group at the start of this batch */
        for (long e = 0; e < epochs; e++) {
            for (long start = 0; start < n_order; start += BATCH_SIZE) {
                const long n = n_order - start < BATCH_SIZE ? n_order - start : BATCH_SIZE;
                const long *index = order + e * n_order + start;
                const long groups = (n + LANES - 1) / LANES;
                const double scale = (double)n * STEPS;
                const int last = e == epochs - 1 && start + BATCH_SIZE >= n_order;
                w->wrote0 = w->wrote1 = 0;
                w->wrote_bias = 0;
                w->energy = 0;
                /* every thread takes the next sample until none is left, so
                 * each one overshoots the count exactly once per batch */
                for (;;) {
                    long gi = atomic_fetch_add_explicit(&next_group, 1, memory_order_relaxed) - base;
                    if (gi >= groups) break;
                    long first = gi * LANES;
                    long lanes = n - first < LANES ? n - first : LANES;
                    train_lanes(net, w, sp, targets, index + first, lanes, last);
                }
                base += groups + threads;
                barrier_wait(&barrier);
                /* barrier above: every sample's gradient is in */
                if (tid == 0 && last) {
                    double energy = 0;
                    for (int k = 0; k < threads; k++) energy += works[k]->energy;
                    last_energy = energy / scale;
                }
                /* Each thread sums a contiguous block of rows of each layer's
                 * gradient over the threads and applies it; a row no thread
                 * wrote has a zero gradient and leaves its weights as they
                 * are. */
                const double *restrict sum = w->sum;
                for (long r = (n_in + 1) * tid / threads; r < (n_in + 1) * (tid + 1) / threads; r++) {
                    if (!sum_row(w->sum, works, threads, 0, r, n_in, n_hid)) continue;
                    real *restrict dst = r < n_in ? net->w0 + r * n_hid : net->b0;
                    for (long h = 0; h < n_hid; h++) dst[h] -= (real)(lr * sum[h] / scale);
                }
                for (long r = (n_hid + 1) * tid / threads; r < (n_hid + 1) * (tid + 1) / threads; r++) {
                    if (!sum_row(w->sum, works, threads, 1, r, n_hid, n_out)) continue;
                    if (r == n_hid) {
                        for (long o = 0; o < n_out; o++) net->b1[o] -= (real)(lr * sum[o] / scale);
                        continue;
                    }
                    for (long o = 0; o < n_out; o++) {
                        real updated = net->w1[r * n_out + o] - (real)(lr * sum[o] / scale);
                        net->w1[r * n_out + o] = updated;
                        net->w1t[o * n_hid + r] = updated;
                    }
                }
                barrier_wait(&barrier);
                /* barrier above: the weights are updated for the next batch */
            }
        }
    }
    return last_energy;
}

/* Free inference: no teacher, no feedback, one feedforward IF chain.
 * Samples are independent, so they run in parallel with per-sample scratch. */
static void spike_counts(const Net *net, const uint64_t *masks, long n, double *counts) {
    const long n_hid = net->n_hid, n_out = net->n_out;
    if (n_hid > MAX_WIDTH || n_out > MAX_WIDTH) die("this build assumes layers of at most 64 units");
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long s = 0; s < n; s++) {
        real vh[MAX_WIDTH] = {0}, vo[MAX_WIDTH] = {0};
        real charge[MAX_WIDTH], ocharge[MAX_WIDTH], hspk[MAX_WIDTH];
        double *cnt = counts + s * n_out;
        for (long o = 0; o < n_out; o++) cnt[o] = 0;
        for (int t = 0; t < STEPS; t++) {
            uint64_t bits = masks[s * STEPS + t];
            for (long h = 0; h < n_hid; h++) charge[h] = net->b0[h];
            for (uint64_t m = bits; m; m &= m - 1) {
                const real *row = net->w0 + (long)__builtin_ctzll(m) * n_hid;
                for (long h = 0; h < n_hid; h++) charge[h] += row[h];
            }
            for (long h = 0; h < n_hid; h++) {
                real u = vh[h] + charge[h];
                real fired = u >= THRESHOLD ? (real)1 : (real)0;
                vh[h] = u - THRESHOLD * fired;
                hspk[h] = fired;
            }
            uint32_t lo = 0, hi = 0;
            for (long h = 0; h < n_hid && h < 32; h++) lo += (uint32_t)hspk[h] << h;
            for (long h = 32; h < n_hid; h++) hi += (uint32_t)hspk[h] << (h - 32);
            uint64_t hbits = lo | (uint64_t)hi << 32;
            for (long o = 0; o < n_out; o++) ocharge[o] = net->b1[o];
            for (uint64_t m = hbits; m; m &= m - 1) {
                const real *row = net->w1 + (long)__builtin_ctzll(m) * n_out;
                SIMD
                for (long o = 0; o < n_out; o++) ocharge[o] += row[o];
            }
            SIMD
            for (long o = 0; o < n_out; o++) {
                real u = vo[o] + ocharge[o];
                real fired = u >= THRESHOLD ? (real)1 : (real)0;
                vo[o] = u - THRESHOLD * fired;
                cnt[o] += fired;
            }
        }
    }
}

/* The encoder only sees x, so its spike pattern is fixed for the whole run.
 * One 64-bit mask per (sample, step); bit i is input neuron i firing. The
 * classes of identical trains (see Spikes) are found here too. */
_Static_assert(STEPS <= 32, "a spike train is held in 32 bits");
static Spikes encode(const double *x, long n, long n_in) {
    if (n_in > 64) die("this build assumes at most 64 input neurons");
    Spikes sp;
    uint64_t *masks = sp.masks = xalloc((size_t)n * STEPS * sizeof(uint64_t));
    sp.cmasks = xalloc((size_t)n * STEPS * sizeof(uint64_t));
    sp.members = xalloc((size_t)n * 64);
    sp.start = xalloc((size_t)n * 65);
    sp.n_class = xalloc((size_t)n);
    /* Samples are independent. Each input's 32-step train is built in
     * 32-bit lanes, which vectorise; the per-step masks are assembled from
     * the classes below rather than bit by bit. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long s = 0; s < n; s++) {
        real v[64] = {0}, drive[64];
        uint32_t train[64] = {0};
        for (long i = 0; i < n_in; i++) drive[i] = INPUT_GAIN * (real)x[s * n_in + i];
        for (int t = 0; t < STEPS; t++) {
            SIMD
            for (long i = 0; i < n_in; i++) {
                real u = v[i] + drive[i];
                uint32_t fire = u >= THRESHOLD;
                train[i] |= fire << t;
                v[i] = u - THRESHOLD * (real)fire;
            }
        }
        /* classes in order of their first member; silent inputs join none */
        uint32_t ctrain[64];
        int cls[64], count[64] = {0}, nc = 0;
        for (long i = 0; i < n_in; i++) {
            cls[i] = -1;
            if (!train[i]) continue;
            int c = 0;
            while (c < nc && ctrain[c] != train[i]) c++;
            if (c == nc) ctrain[nc++] = train[i];
            cls[i] = c;
            count[c]++;
        }
        uint8_t *start = sp.start + s * 65, *members = sp.members + s * 64;
        int fill[64];
        start[0] = 0;
        for (int c = 0; c < nc; c++) {
            fill[c] = start[c];
            start[c + 1] = (uint8_t)(start[c] + count[c]);
        }
        for (long i = 0; i < n_in; i++)
            if (cls[i] >= 0) members[fill[cls[i]]++] = (uint8_t)i;
        uint64_t in_class[64] = {0};
        for (long i = 0; i < n_in; i++)
            if (cls[i] >= 0) in_class[cls[i]] |= (uint64_t)1 << i;
        for (int t = 0; t < STEPS; t++) {
            uint64_t cm = 0, bits = 0;
            for (int c = 0; c < nc; c++) {
                uint64_t fire = ctrain[c] >> t & 1;
                cm |= fire << c;
                bits |= in_class[c] & -fire;
            }
            sp.cmasks[s * STEPS + t] = cm;
            masks[s * STEPS + t] = bits;
        }
        sp.n_class[s] = (uint8_t)nc;
    }
    return sp;
}

static Net net_from(const Bundle *in, const char *prefix) {
    char name[64];
    Net net;
    snprintf(name, sizeof name, "%sweight_0", prefix);
    const Array *w0 = need(in, name);
    snprintf(name, sizeof name, "%sweight_1", prefix);
    const Array *w1 = need(in, name);
    snprintf(name, sizeof name, "%sbias_0", prefix);
    const Array *b0 = need(in, name);
    snprintf(name, sizeof name, "%sbias_1", prefix);
    const Array *b1 = need(in, name);
    net.n_in = w0->dim[0];
    net.n_hid = w0->dim[1];
    net.n_label = w1->dim[1];
    net.n_out = (net.n_label + OUT_PAD - 1) / OUT_PAD * OUT_PAD;
    net.w0 = xalloc((size_t)w0->count * sizeof(real));
    net.w1 = xalloc((size_t)net.n_hid * net.n_out * sizeof(real));
    net.b0 = xalloc((size_t)b0->count * sizeof(real));
    net.b1 = xalloc((size_t)net.n_out * sizeof(real));
    for (long i = 0; i < w0->count; i++) net.w0[i] = (real)w0->data[i];
    for (long i = 0; i < b0->count; i++) net.b0[i] = (real)b0->data[i];
    zero_real(net.w1, net.n_hid * net.n_out);
    zero_real(net.b1, net.n_out);
    for (long h = 0; h < net.n_hid; h++)
        for (long o = 0; o < net.n_label; o++)
            net.w1[h * net.n_out + o] = (real)w1->data[h * net.n_label + o];
    for (long o = 0; o < net.n_label; o++) net.b1[o] = (real)b1->data[o];
    net.w1t = xalloc((size_t)net.n_hid * net.n_out * sizeof(real));
    net_transpose(&net);
    return net;
}

/* The trained parameters as float64 arrays in the contest's shapes, with the
 * output padding dropped. */
typedef struct { double *w0, *b0, *w1, *b1; } Export;

static Export net_export(const Net *net) {
    Export x;
    x.w0 = xalloc((size_t)net->n_in * net->n_hid * sizeof(double));
    x.b0 = xalloc((size_t)net->n_hid * sizeof(double));
    x.w1 = xalloc((size_t)net->n_hid * net->n_label * sizeof(double));
    x.b1 = xalloc((size_t)net->n_label * sizeof(double));
    for (long i = 0; i < net->n_in * net->n_hid; i++) x.w0[i] = net->w0[i];
    for (long h = 0; h < net->n_hid; h++) x.b0[h] = net->b0[h];
    for (long h = 0; h < net->n_hid; h++)
        for (long o = 0; o < net->n_label; o++)
            x.w1[h * net->n_label + o] = net->w1[h * net->n_out + o];
    for (long o = 0; o < net->n_label; o++) x.b1[o] = net->b1[o];
    return x;
}

static double *one_hot(const double *labels, long n, long classes) {
    double *t = xalloc((size_t)n * classes * sizeof(double));
    memset(t, 0, (size_t)n * classes * sizeof(double));
    for (long i = 0; i < n; i++) t[i * classes + (long)labels[i]] = 1;
    return t;
}

static real *to_real(const double *src, long n) {
    real *dst = xalloc((size_t)n * sizeof(real));
    for (long i = 0; i < n; i++) dst[i] = (real)src[i];
    return dst;
}

/* ------------------------------------------------------------- the commands */

static void cmd_run(const char *source, const char *dest) {
    PHASE_START();
    Bundle in = read_text(source);
    PHASE("parse");
    Net net = net_from(&in, "");
    const Array *x_train = need(&in, "x_train");
    const Array *y_train = need(&in, "y_train");
    const Array *x_val = need(&in, "x_val");
    const Array *order = need(&in, "epoch_order");
    long n_train = x_train->dim[0], n_val = x_val->dim[0];

    Spikes train_spikes = encode(x_train->data, n_train, net.n_in);
    double *targets_d = one_hot(y_train->data, n_train, net.n_out);
    real *targets = to_real(targets_d, n_train * net.n_out);
    free(targets_d);
    PHASE("encode");

    /* Every core, with the batch's samples handed out one at a time
     * (next_group in train_run): each batch ends in a barrier, so with a
     * static split a background wakeup on one core (jtop runs as root on the
     * Orin) holds every thread there, while handing samples out one by one
     * lets the other cores take the delayed core's share. Measured on the
     * Orin: 6 threads static 807 ms median (sd 132), dynamic 665 ms.
     *
     * The training barriers are our own (barrier_wait: spin 10 us, then
     * sleep). Outside training, libgomp's idle threads sleep
     * (OMP_WAIT_POLICY=passive, set in run.sh): its spinning default made
     * runs 20 to 60 times slower with one low-priority process competing for
     * a core, as a descheduled thread held a barrier while the others burned
     * the CPU it needed.
     *
     * Threads are not pinned to cores. Pinned was faster on an idle Orin
     * (231 against 239 ms), but judge.py scores each run with multithreaded
     * NumPy, whose OpenBLAS workers are still busy-waiting when the next run
     * starts, and there unpinned threads can move off the busy cores: median
     * of five judged runs 0.252 s unpinned, 0.265 s pinned.
     *
     * Which thread takes which sample does not change the result: the
     * partials are float64 sums of float32 terms, and repeated runs give
     * bit-identical weights. OMP_NUM_THREADS overrides the count. */
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    Work **works = xalloc((size_t)threads * sizeof(Work *));
    for (int k = 0; k < threads; k++) works[k] = work_new(net.n_in, net.n_hid, net.n_out);

    long epochs = order->dim[0];
    long *order_index = xalloc((size_t)epochs * n_train * sizeof(long));
    for (long i = 0; i < epochs * n_train; i++) order_index[i] = (long)order->data[i];
    train_run(&net, works, threads, &train_spikes, targets, order_index, n_train, epochs,
              LEARNING_RATE);

    PHASE("train");
    Spikes val_spikes = encode(x_val->data, n_val, net.n_in);
    double *counts = xalloc((size_t)n_val * net.n_out * sizeof(double));
    spike_counts(&net, val_spikes.masks, n_val, counts);
    double *predictions = xalloc((size_t)n_val * sizeof(double));
    for (long s = 0; s < n_val; s++) {
        long best = 0;
        for (long o = 1; o < net.n_label; o++)
            if (counts[s * net.n_out + o] > counts[s * net.n_out + best]) best = o;
        predictions[s] = (double)best;
    }

    PHASE("inference");
    Export x = net_export(&net);
    Out out[] = {
        {"weight_0", 2, {net.n_in, net.n_hid}, x.w0, 0},
        {"bias_0", 1, {net.n_hid}, x.b0, 0},
        {"weight_1", 2, {net.n_hid, net.n_label}, x.w1, 0},
        {"bias_1", 1, {net.n_label}, x.b1, 0},
        {"predictions", 1, {n_val}, predictions, 1},
    };
    write_text(dest, out, 5);
    PHASE("write");
}

static void cmd_check(const char *source, const char *dest) {
    Bundle in = read_text(source);

    /* Four steps of one IF pair and one eligibility trace, from zero state.
     * charge drives the neuron; pre and error go straight into elig_step. */
    const Array *charge = need(&in, "charge");
    const Array *pre = need(&in, "pre");
    const Array *error = need(&in, "error");
    long T = charge->dim[0], probe_in = pre->dim[1], probe_out = charge->dim[1];
    long rows = probe_in + 1;

    real *v = xalloc((size_t)rows * probe_out * sizeof(real));
    real *trace = xalloc((size_t)rows * probe_out * sizeof(real));
    double *grad = xalloc((size_t)rows * probe_out * sizeof(double));
    memset(v, 0, (size_t)rows * probe_out * sizeof(real));
    memset(trace, 0, (size_t)rows * probe_out * sizeof(real));
    memset(grad, 0, (size_t)rows * probe_out * sizeof(double));
    real *probe_v = xalloc((size_t)probe_out * sizeof(real));
    real *slope = xalloc((size_t)probe_out * sizeof(real));
    real *pre_row = xalloc((size_t)rows * sizeof(real));
    real *err_row = xalloc((size_t)probe_out * sizeof(real));
    real *probe_pre = xalloc((size_t)T * rows * sizeof(real));
    real *probe_slope = xalloc((size_t)T * probe_out * sizeof(real));
    real *probe_err = xalloc((size_t)T * probe_out * sizeof(real));
    zero_real(probe_v, probe_out);

    double *spikes = xalloc((size_t)T * probe_out * sizeof(double));
    double *voltage = xalloc((size_t)T * probe_out * sizeof(double));
    double *elig = xalloc((size_t)T * rows * probe_out * sizeof(double));

    pre_row[probe_in] = (real)1;
    for (long t = 0; t < T; t++) {
        for (long j = 0; j < probe_out; j++) {
            real u = probe_v[j] + (real)charge->data[t * probe_out + j];
            real fired = u >= THRESHOLD ? (real)1 : (real)0;
            probe_v[j] = u - THRESHOLD * fired;
            spikes[t * probe_out + j] = fired;
            voltage[t * probe_out + j] = probe_v[j];
            slope[j] = surrogate(u);
            err_row[j] = (real)error->data[t * probe_out + j];
        }
        for (long i = 0; i < probe_in; i++) pre_row[i] = (real)pre->data[t * probe_in + i];
        memcpy(probe_pre + t * rows, pre_row, (size_t)rows * sizeof(real));
        memcpy(probe_slope + t * probe_out, slope, (size_t)probe_out * sizeof(real));
        memcpy(probe_err + t * probe_out, err_row, (size_t)probe_out * sizeof(real));
        elig_step(v, trace, grad, pre_row, slope, err_row, rows, probe_out);
        for (long i = 0; i < rows * probe_out; i++) elig[t * rows * probe_out + i] = trace[i];
    }

    /* gradient_sum comes from the production path: the same elig_accumulate()
     * the training loop uses, with a dense outer product because the probe's
     * presynaptic values are arbitrary rather than binary. The explicit
     * recursion above is what produces the eligibility trace itself, and the
     * two must agree -- they are the same quantity. */
    real *probe_E = xalloc((size_t)probe_out * sizeof(real));
    real *probe_h = xalloc((size_t)probe_out * sizeof(real));
    real *closed_acc = xalloc((size_t)rows * probe_out * sizeof(real));
    zero_real(closed_acc, rows * probe_out);
    elig_accumulate(closed_acc, NULL, probe_pre, probe_slope, probe_err,
                    T, rows, probe_out, probe_E, probe_h);
    double *closed = xalloc((size_t)rows * probe_out * sizeof(double));
    for (long i = 0; i < rows * probe_out; i++) closed[i] = closed_acc[i];
    double worst = 0;
    for (long i = 0; i < rows * probe_out; i++) {
        double d = fabs(closed[i] - grad[i]);
        if (d > worst) worst = d;
    }
    if (worst > 1e-4)
        fprintf(stderr, "pcsnn: closed form and explicit recursion differ by %.3e\n", worst);

    /* One SGD step of the small network on its three samples, then inference. */
    Net net = net_from(&in, "");
    const Array *small_x = need(&in, "small_x");
    const Array *small_y = need(&in, "small_y");
    long n = small_x->dim[0];
    Spikes small = encode(small_x->data, n, net.n_in);
    double *targets_d = one_hot(small_y->data, n, net.n_out);
    real *targets = to_real(targets_d, n * net.n_out);
    free(targets_d);
    Work *work = work_new(net.n_in, net.n_hid, net.n_out);
    Work *works[1] = {work};
    long *index = xalloc((size_t)n * sizeof(long));
    for (long s = 0; s < n; s++) index[s] = s;
    double energy = train_run(&net, works, 1, &small, targets, index, n, 1, LEARNING_RATE);
    double *counts = xalloc((size_t)n * net.n_out * sizeof(double));
    spike_counts(&net, small.masks, n, counts);

    double *small_counts = xalloc((size_t)n * net.n_label * sizeof(double));
    for (long s = 0; s < n; s++)
        for (long o = 0; o < net.n_label; o++)
            small_counts[s * net.n_label + o] = counts[s * net.n_out + o];
    Export x = net_export(&net);

    Out out[] = {
        {"spikes", 2, {T, probe_out}, spikes, 1},
        {"voltage", 2, {T, probe_out}, voltage, 0},
        {"eligibility", 3, {T, rows, probe_out}, elig, 0},
        {"gradient_sum", 2, {rows, probe_out}, closed, 0},
        {"small_energy", 0, {0}, &energy, 0},
        {"small_counts", 2, {n, net.n_label}, small_counts, 1},
        {"updated_weight_0", 2, {net.n_in, net.n_hid}, x.w0, 0},
        {"updated_bias_0", 1, {net.n_hid}, x.b0, 0},
        {"updated_weight_1", 2, {net.n_hid, net.n_label}, x.w1, 0},
        {"updated_bias_1", 1, {net.n_label}, x.b1, 0},
    };
    write_text(dest, out, 10);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s check|run INPUT OUTPUT\n", argv[0]);
        return 2;
    }
    if (!strcmp(argv[1], "check")) cmd_check(argv[2], argv[3]);
    else if (!strcmp(argv[1], "run")) cmd_run(argv[2], argv[3]);
    else die("first argument must be 'check' or 'run'");
    return 0;
}
