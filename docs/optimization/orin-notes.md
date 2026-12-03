# Orin notes: the organizer's Rust version on the judging Orin

Measured 2026-11-30 on the lab's Jetson Orin Nano (hostname `lablcc-desktop`)
over SSH. Every time is
wall-clock time of a cold process unless it says otherwise; "direct" means the
binary was started without bash, "judge" means `judge.py`.

## 1. Machine

| | |
|:--|:--|
| Board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super |
| System | L4T R36.5.2, kernel 5.15.199-tegra, CUDA 12.6.68 |
| Power mode | 15 W (`nvpmodel -q`) |
| CPU | 6 × Cortex-A78AE, all locked at 1.4976 GHz (scaling min = max; governor `schedutil`) |
| GPU clock | 612 MHz |
| L1d / L2 | 64 KB / 256 KB per core |
| L3 | **two 2 MB halves**, cores 0–3 share one, cores 4–5 the other (sysfs `cache/index3/shared_cpu_list`) |

The L3 was listed as "4 MB shared" in `make_figures.py`; `ORIN_CACHES` now
says 2 MB per cluster.

Other load on the machine during these runs: two `jtop` processes and an
`htop` left open, about 8% of one core together (`top`); the GNOME desktop is
running.

## 2. Startup cost

**Login shell.** `bash -l -c true`, 10 runs: median 0.445 s, range
0.440–0.458; bare `bash -c true`: 0.004 s every run. The cost is `/etc/profile.d/jtop_env.sh`
(jetson-stats), which runs `python3` twice, about 0.22 s each (found with
`bash -l -x` and timestamps in `PS4`). With the judge's `bash -l` this was
added to every submission's time, so the judge now runs scripts with plain
`bash` and puts `~/.local/bin`, `~/.cargo/bin` and `/usr/local/cuda/bin` on
PATH itself (public repo `df841a0`, `b4a3e80`).

**CUDA context.** A program that only calls `cudaFree(0)`: median 0.112 s
(7 runs, 0.111–0.115) with `CUDA_MODULE_LOADING=LAZY`, 0.107 s (0.107–0.112)
with `EAGER`; adding one empty kernel and a sync: 0.109 s. An empty C program:
0.002 s. The first run was not slower than later ones.

**GPU shader cache.** The NVIDIA driver caches compiled Vulkan pipelines in
`~/.cache/nvidia` (48 MB on this account). With that folder moved away, the
wgpu version's "buffers and pipelines" phase took 400 ms instead of 10 ms
(161 → 562 ms after start), once; the next run was back to normal. This is why
the first timed judge run of a freshly built GPU version is slow (1.2–1.5 s,
then 0.8 s): `check.sh` runs first but on the 3→2→2 network, and the sizes are
compiled into the shader, so the contest-size shader is still uncached. With
3 timed runs, the median hides one cold run.

**Run-to-run noise** (CPU version, 6 threads). `judge.py --runs 10`: every run
PASS at 335/360, printed as 1.0 or 1.1 s (the judge prints tenths). The same
`bash run.sh` timed with ms precision, 10 runs: 1.047, 1.118, 1.057, 1.046,
1.007, 1.046, 1.008, 1.085, 1.028, 1.094 s; median 1.047, mean 1.054, range
1.007–1.118, spread (max − min) / median = 11%. A 3-run median of this
distribution moves by a few percent, so **entries within roughly 5% of each
other (about 0.05 s here) are not reliably ordered**, and at tenths the judge
cannot separate them at all.

## 3. Steps

`bench_organizer.py --references`, 3 runs per step, medians; JSON in
[bench-lablcc-desktop.json](bench-lablcc-desktop.json), figure in
[figures/orin/steps.png](figures/orin/steps.png). Every step and reference
passed. **The two machines are not timed the same way:** the Orin runs went
through the judge's plain `bash`, the desktop ones through Git Bash as a login
shell, which the handoff estimates at about 0.4 s per run. So the desktop's
sub-second numbers are mostly shell startup, and the last column below is not
the ratio of the programs themselves for the fast steps.

| step | Orin (s) | desktop (s) | Orin ÷ desktop | validation (Orin) |
|:--|--:|--:|--:|--:|
| baseline | 26.15 | 11.62 | 2.3 | 335 |
| reuse buffers | 22.87 | 10.04 | 2.3 | 335 |
| dedup rows | 12.67 | 5.07 | 2.5 | 335 |
| credit per row | 11.33 | 4.89 | 2.3 | 341 |
| input groups | 10.64 | 4.41 | 2.4 | 340 |
| sample-major | 10.08 | 3.40 | 3.0 | 337 |
| rows in registers | 8.29 | 3.15 | 2.6 | 337 |
| forward micro | 6.88 | 2.76 | 2.5 | 337 |
| float32 | 4.30 | 2.15 | 2.0 | 339 |
| 6 threads | 1.05 | 1.02 | (shell) | 335 |
| reverse mode (not causal) | 0.88 | 0.93 | (shell) | 339 |
| GPU (wgpu) | 0.81 | 0.67 | (shell) | 338 |
| NumPy reference | 178.37 | 97.13 | 1.8 | 338 |
| Lua reference (LuaJIT) | 105.15 | 38.77 | 2.7 | 335 |

Spread within a step was small (most within 1%); exceptions: credit per row
11.09–12.27, input groups 10.37–13.04 (one slow first run), NumPy
172.0–198.6.

Observations, not explained:
- Single-thread steps run 2.0–2.6× slower on the Orin, except
  **sample-major**, which saved 23% on the desktop (4.41 → 3.40 s) but only
  5% on the Orin (10.64 → 10.08 s).
- 6 threads give 4.1× on the Orin (4.30 → 1.05 s).

## 4. The current version (6 threads, float32)

| | judge, `bash -l` | judge, plain `bash` | direct, 3 runs | validation |
|:--|--:|--:|--:|--:|
| CPU | 1.4 s (1.3–1.5) | 1.1 s | 1.02–1.05 s | 335/360 |
| GPU (wgpu) | 1.1 s (1.1–1.5) | 0.8 s | 0.80–0.80 s | 338/360 |

The judge prints tenths of a second; each judge line is the median of 3 runs.

**CPU, by phase** (temporary `PCSNN_TIMING` print, 3 runs): reading
`inputs.txt` 8 ms; training 1.0–1.1 s, of which the serial part between
batches (filling the batch, adding the chunk gradients, SGD) is 42–46 ms;
predicting and writing 7 ms.

**GPU, by phase** (`PCSNN_GPU_INFO=1`, 2 runs): device ready at 150–152 ms,
buffers and pipelines at 159–162 ms, training done at 673–675 ms, so training
takes about 0.51 s (85 ms on the desktop's RTX 3060). Adapter: "NVIDIA Tegra
Orin (nvgpu)", Vulkan, driver 540.5.0.

## 5. Threads

Direct runs, 3 each:

| threads | 1 | 2 | 3 | 4 | 5 | 6 |
|:--|--:|--:|--:|--:|--:|--:|
| time (s) | 4.39–4.41 | 2.28–2.34 | 1.72–1.73 | 1.22–1.25 | 1.18–1.19 | 1.02–1.06 |

6 threads give 4.3×, not 6×. Summing each thread's time inside the work
function (temporary build): 4.36 s at 1 thread, 4.55–4.60 s at 6, so running
six at once makes the work itself only about 5% slower. Spread over 6 threads
that is about 0.76 s, but the parallel part took 0.98–1.06 s: **threads wait
about 0.22–0.30 s per run, cause unknown.** Ruled out so far:

- Uneven chunks: `CHUNK` 1, 2, 4 give 1.00–1.13, 1.00–1.05, 1.00–1.07 s
  (5 runs each); 8 is worse, 1.18–1.22 s.
- Slow barrier wake-ups: a spinning barrier instead of `std::sync::Barrier`
  gave 0.99–1.13 s (5 runs), no change. Not kept.

**Six independent single-thread processes at once** (task 6): 4.46, 4.46,
4.48, 4.49, 4.62, 4.63 s, against 4.41–4.42 s for one alone (3 runs). So the
hardware loses only 1–5% with all six cores busy; the clocks are locked, so
there is no all-core clock drop (the desktop lost 36% here). The 0.22–0.30 s
of waiting in the threaded version is therefore not hardware contention but
something in how the threads work together. Which processes landed on which
cluster was not recorded.

Untested: the L3 split between cores 0–3 and 4–5 (threads on different
clusters share no L3), the background `jtop`/`htop`, false sharing of the
chunk results.

## 6. Profile

`perf` works without sudo through the installed
`/usr/lib/linux-tools/5.15.0-202-generic/perf` (`/usr/bin/perf` refuses
because the kernel version differs; `perf_event_paranoid` = 2 allows
user-space sampling of one's own processes). Everything is inlined into the
training closure (95% of samples), so a temporary copy marked the main
functions `#[inline(never)]` (that copy is 6–25% slower; read the shares, not
its times). 6 threads, `-F 4999`:

| function | share |
|:--|--:|
| `row_eligibility` (one instance) | 25% |
| `row_eligibility` (the other) | 11% |
| forward pass in the training closure | 22% |
| `InputGroups::reset` | 11% |
| `weighted_sum` | 10% |
| `SampleGroups::charge` | 9% |
| `if_step` | 5.5% |
| memcpy, memset, rest | about 4% |

Which `row_eligibility` instance is layer 0 was not checked. The eligibility
is about a third of the work; the forward pass is now as large.

## 7. Branches (task 5)

`perf stat`, 1 thread. The generic `branches` event is not supported here, so
the raw Armv8 events were used: `r21` (BR_RETIRED) and `r22`
(BR_MIS_PRED_RETIRED).

| | |
|:--|--:|
| instructions | 19.62 G |
| cycles | 6.57 G (IPC 2.99) |
| branches | 2.31 G (11.8% of instructions) |
| mispredicted | 44.1 M, **1.9%** of branches |

At 1.9% and an IPC near 3, the Orin predicts the spike trains well too, which
fits the desktop's finding that branchless charge sums did not help. A
mispredict costs on the order of 10–15 cycles on this core (not measured), so
44 M of them would be roughly 0.4–0.7 G of the 6.57 G cycles: worth knowing,
not the main cost.

## 8. Block sizes (task 6)

5 direct runs each, run one after another: `HIDDEN_BLOCK`/`OUTPUT_BLOCK`
32/10 (default) 1.07–1.13 s, 16/10 0.99–1.05 s, 32/12 1.03–1.15 s. The default
looked slow in that batch, so 32 vs 16 was repeated **interleaved**, 10 rounds:

| `HIDDEN_BLOCK` | median | mean | range |
|:--|--:|--:|--:|
| 32 (default) | 1.033 s | 1.034 s | 1.010–1.063 |
| 16 | 1.008 s | 1.013 s | 0.980–1.064 |

16 is about 2% faster in the middle, with overlapping ranges. Not clearly
better, so the default stays (the handoff's rule); validation for 16 was not
scored. `OUTPUT_BLOCK` 12 showed nothing.

## 9. GPU (task 7)

5 direct runs at `WG` = 128: device ready at 152–165 ms, training (from
"buffers and pipelines" to "training done") 513.1–513.5 ms. Workgroup size,
3 direct runs each plus one judge run for validation:

| `WG` | training (ms) | validation |
|:--|--:|--:|
| 32 | 603.7–604.3 | 338/360 |
| 64 | 563.9–564.6 | 338/360 |
| 128 (default) | 513.2–513.4 | 338/360 |
| 256 | 500.3–500.6 | 338/360 |

256 saves 13 ms (2.5%) of training, about 1.6% of the whole run. Small, but
the spread within each setting is under 1 ms, so it is real; not committed,
since the handoff asks only for clear wins and this is the user's call. The
judge's single runs in this sweep (1.2–1.3 s, except 0.8 s for 128) are the
uncached-shader effect from section 2, not the workgroup size.

## 10. Suggestions for the judge (not done)

- Print times in milliseconds: at tenths, the CPU version shows 1.0 and 1.1 s
  in alternate runs, and sub-second entries tie.
- Decide whether a GPU entry's first timed run should pay for shader
  compilation (about 0.4 s here). Options: accept it, since the median of 3
  hides one cold run; or allow `build.sh` to warm the driver cache, which is
  arguably compilation, not precomputation.

## 11. Second round, 2026-12-01 (organizer's version only)

Measured on the same Orin over SSH from a scratch copy in
`organizer-dev` (no contestant material read; the round
stopped when contestant-derived hints came up). Times are direct runs of the
binary, interleaved A/B; "1 thread" means `PCSNN_THREADS=1`, which varies by
about 0.3% run to run, against 5-15% for 6 threads.

**Result.** Start of the day (`d767601`+GPU commit, causal, 6 threads):
median 1024 ms. End (`df7630c`, reverse mode by default): median 404 ms,
range 369-451 (8 interleaved rounds, 8/8 faster). Validation on the Orin's own
output, scored with judge.py's functions: 339/360; check passes.

**Steps, in order** (each its own commit with the numbers):

| change | measured | output |
|:--|:--|:--|
| main thread sums chunks while the last ones run; one barrier per batch | 1024 -> 983 ms (6 thr) | identical |
| pixel spike trains simulated once per run | 1006 -> 965 ms | identical |
| spinning barrier instead of std's Barrier | reverse 835 -> 758 ms | identical |
| reverse-mode eligibility by default (rules allow it) | ~960 -> ~760 ms | 339/360 (x86) |
| weighted_sum over a bitmask of fired inputs | 1 thr 3161 -> 3000 | identical |
| hidden charge, reverse pass, feedback message in registers | 3000 -> 2585 | identical |
| fused hidden pass; output charge in registers; zero pixels skipped | 2563 -> 2420 | identical |
| fused multiply-add (message, reverse pass) | 2424 -> 2315 | Orin 336/360 |
| chunks of decreasing size 6x6, 3x4, 4x2, 8x1 | 6 thr 562 -> 524 | Orin 339/360 |
| row_influence in registers; history not zeroed | 2344 -> 2276 | identical |
| input grouping built once per run | 2270 -> 2140 | identical |
| per-step masks of firing groups | 2140 -> 1980 | identical |
| layer-0 row sums vectorized again (padded credit rows) | 1976 -> 1931 | identical |
| PC energy summed once per sample from the history | 1930 -> 1780 | identical |
| main thread adds ready chunks between its own chunks | 6 thr 412.5 -> 394 | identical |
| parallel parse and predict | parse 8.1 -> ~5 ms, predict 4.5 -> 1.9 ms | identical |

**Findings.**
- Late wake-ups: with std's Barrier the slowest worker per batch started
  0.4-0.5 ms late at p90 (median 10 us); 88-94% of late starts were on a CPU
  already running another training thread (`sched_getcpu`). The cstate c7 is
  disabled on this board, so idle exit latency is not the cause. Pinning fixed
  it for the old code (52 ms, 10/10) but did nothing once the reduction
  overlapped the tail and, later, once the barrier spun; not kept.
- `perf stat`, 1 thread, at the end: IPC 3.1, 8.3 G instructions (11.1 G
  before the second half of the round), about 2,400 per sample-step, branch
  mispredicts 13 M (1.6%), L1d misses 0.26%: the cost is instruction count.
- Per-batch timestamps at the end, good run: busy 300 ms per thread, 35 ms
  idle inside the parallel part (batch tails), ~10 ms serial (fill, reduce
  tail, SGD), ~10 ms fixed (parse, predict, process). Bad runs (up to ~450 ms)
  add rare 1-2 ms stalls of single batches, apparently other processes taking a
  core (`jtop` twice, `htop` running).
- 5 threads instead of 6: 561.5 vs 495.5 ms median; 6 stays.

**Methods that misled, now dropped.** Duplicating a part with
`std::hint::black_box` between the copies inflated every variant by the same
~1.4 s (black_box inside hot loops pessimizes the whole loop); a shared cargo
target dir once made five "variants" the same binary; changing the slope
formula to time the divide changed learning and hence the amount of work. Only
direct interleaved A/B of real changes was trusted.

**Tried and not kept.** Per-neuron energy sums in the step loop (+53 ms);
fused 12-wide output pass (+140 ms, compiled scalar); OUTPUT_BLOCK 12 with
whole-array output loop (+150 ms, scalar) and 16 (+22 ms, vectorized but more
padded work); Newton reciprocal for the surrogate's divide (+185 ms); vector
mask build for the output charge (+26 ms); `-C target-cpu=native`
(cortex-a78ae, +14 ms); CHUNK 1 or 2 with equal chunks; the residue-sum trick
for periodic input trains (would save ~1.6%, not done).

## 12. Third round, 2026-12-01 evening (organizer's version only)

Fresh scratch copy `organizer-dev/r3`, started from
`22af9a0` in a new session; no contestant material read or relayed. Same
method as section 11: direct runs, 1 thread for steps (about 0.5% run to
run), `perf stat` instructions, md5 of the output, interleaved A/B for 6
threads. Every step's output and check output are byte-identical to the
start (run md5 `d00939d4`, check md5 `83b63dc0`), so validation stays at
339/360.

| change | 1 thread | instructions |
|:--|:--|:--|
| start (`22af9a0`) | 1790 ms | 8.24 G |
| hidden pass builds the spike mask | 1697 | 7.96 G |
| feedback only from outputs that send (1.13 of 10 per step) | 1685 | 7.88 G |
| NEON hidden step, output charge, feedback | 1583 | 6.85 G |
| NEON output layer, history padded to 12 | 1445 | 6.01 G |
| firing masks and bias group once per run | 1398 | 5.76 G |
| NEON reverse pass in registers | 1343 | 5.41 G |
| NEON row sums | 1329 | 5.21 G |

6 threads, start vs end, 10 interleaved rounds: median 401.5 -> 308.5 ms
(mean 396.6 -> 313.2, range 283-356), faster in 10/10. After the first
NEON step: 390 -> 361 ms, 9/10.

**Findings.**
- Divide throughput, measured with an inline-asm loop of independent
  divides: `fdiv v.4s` 4.0 ns (6 cycles at 1.4976 GHz), `fdiv s` 1.0 ns
  (1.5 cycles), `fmul v.4s` 0.33 ns (0.5 cycles). Per element a vector
  divide costs the same as a scalar one, so SIMD saves nothing on the 42
  surrogate-slope divides per step: about 146 ms of divider time per
  1-thread run with the exact formula.
- Workload, per training sample (averaged over the run): 14.4 groups from
  33.8 firing inputs, 148 group spikes, 134 hidden spikes (4.2 per step),
  and 284 of the 320 output errors exactly zero.
- Three times the autovectorized code was the problem, not the idea: the
  12-wide output loop (and a fused message) ran slower than the scalar
  code; the sparse message first compiled to 32 scalar `fmadd` (sums kept
  in scalar registers across the bit loop); `History::reverse` kept its
  running sums on the stack. Whether `loss_and_gradients` is inlined into
  the worker closure also flipped between edits. Hand-written NEON fixed
  the code shape; the portable loops stay for x86 and `PCSNN_NEON=0`, and
  `neon_matches_portable` checks bit equality on the Orin.
- At the end, 1329 / 6 = 221 ms of compute against 308 ms with 6 threads:
  about 87 ms (28%) is threading overhead (batch tails, serial part,
  stalls), now the largest part not yet worked on.

**Tried and not kept.** 12-wide output layer through the autovectorizer
(+150 to +165 ms with or without the history memcpy fixed); message
fused into the output block (+200 ms); sparse message with register sums
(+60 ms, scalar code).

### 12b. Threads, same evening

The Orin had an interactive `jtop` client and `htop` open (in tmux, 5 h
42 m). With them open, 6–27 batches per run took over 0.4 ms (typical
143 us), adding 10–49 ms; with them closed (root `jtop --force` service
still running), 1–6 batches and 0.3–9.5 ms. Every number below is with
them closed. Judging should be done with interactive monitors closed.

Per-batch timestamps (6 threads, good run, before the changes): busy time
summed over threads 1329 ms, the same as 1 thread (no slowdown from
sharing); waiting for each batch's last chunk ~100–145 thread-ms; serial
part (last chunk end to next batch) ~21 ms; process start 1.6 ms and exit
~1.6 ms (not a lever).

| change | 6 threads, median of 16 interleaved | output |
|:--|:--|:--|
| any thread adds chunks; last adder does SGD and opens the batch | 275.5 -> 271.5 (12/16), max 372 -> 289 | identical |
| W1 copies rebuilt once per SGD step per thread | 273.5 -> 266.0 (15/16); 1 thread 1329 -> 1309 | identical |

- Per-chunk setup measured inside loss_and_gradients: 3.0 us a chunk at 1
  thread, 4.0 us at 6 (104 / 138 ms per run); about half is the group
  weight sums (per-sample work).
- Not kept: idle threads also competing for the reduction lock (+4.5 ms,
  2/16); SGD multiplying by 1/2048 instead of dividing (bitwise the same,
  no measurable change; the SGD step stays at 2.7 us a batch, so the
  divides were not its cost); ordering chunks by predicted cost (single
  samples take 13.9–15.2 us p10–p90, and neither group counts nor the
  previous epoch's time correlate with it, |r| < 0.03).
- Left: the batch tail has a floor of about 7 ms (64 samples on 6 threads
  means some run 11 and others 10); the serial part is ~11 ms a run (last
  adds 3.6 us + SGD 2.7 us a batch); the start gap ~5 ms.

### 12c. GPU, same evening

Current GPU version at the start (`3e1dd9c`, causal): device ready ~150 ms,
pipelines ~10 ms with a shader-cache hit (370–400 ms on a miss), training
~513 ms, wall ~791 ms. Then:

- **Floor.** Both kernels returning at once: wall 312–342 ms with a cache
  hit. 3,400 dispatches cost ~20 ms (~6 us each). From the end of training
  to exit takes ~100 ms: dropping the wgpu device takes ~104 ms, and with
  every wgpu object `mem::forget`-ed the same ~100 ms moves to process
  exit (the driver closing the context). So no GPU version can beat the
  CPU's 266 ms here.
- **Where the 516 ms of training went** (each part removed in turn):
  per-sample setup ~112, the 32 steps ~276 (~5 us a step), energy and
  eligibility ~71, gradient writes ~16, update ~22, rest ~20.

| step | training | output |
|:--|:--|:--|
| reverse mode (default; causal kept) | 513 -> ~515 ms | 337/360, check passes both modes |
| groups built once on the CPU and uploaded | -> 444 ms | identical |
| hidden charge from CPU-built firing masks | -> 437 ms | identical |

Whole run 743 ms with a shader-cache hit. The cache missed in most runs
this evening (pipelines 360–400 ms), for a reason not looked into; see 12d.

Not kept: one 32-lane subgroup per sample with the step in subgroup
operations (925 ms, slower in every part); workgroup-atomic masks so the
output charge and the message visit only the hidden neurons that fired
and the outputs that send (483–525 ms; the atomics cost ~40 ms, and the
sparse loops were no faster than the dense ones). The step loop is
latency-bound; fewer operations barely help it.

### 12d. GPU shader cache and teardown, 2026-12-02

**Shader cache.** Same binary and input, 6 runs in a row: the "buffers and
pipelines" phase took ~212 ms in 5 and ~13 ms in 1. Every miss appends one
~35 KB entry to the driver's per-program file
(`~/.cache/nvidia/GLCache/677c…/9cf4…/761d634c3ee700a3.{toc,bin}`; all builds
named `pcsnn` share it). Tests, each changing one thing:

| test | result | so |
|:--|:--|:--|
| SPIR-V wgpu-hal hands the driver, dumped from a patched copy, 6 runs | byte-identical every run (`samples`, `update`, wgpu's internal `main`) | not our shader or naga |
| index file: the entries the misses append | the same 16-byte key every time, blobs of 34,860 or 34,861 bytes | the driver computes the same key but does not find the earlier entries |
| ASLR off (`setarch -R`), 8 runs | 3 hits, as with ASLR | not addresses |
| sleep 10/25/50/100 ms between the device and the pipelines, 6 runs each | 1–3 hits each | not a race with a cache load after device creation |
| same cache snapshot restored before each of 6 runs | 2 hits, 4 misses | not decided by the cache contents alone |
| `__GL_SHADER_DISK_CACHE_SIZE=1e9`; `__GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1` (copies, 8 and 16 runs) | 2/8 and 8/16 hits | neither the size limit nor the cleanup (if the driver reads them) |
| fresh empty directory (`__GL_SHADER_DISK_CACHE_PATH`), 10 and 16 runs | 2 misses within the first 4 runs, then 7/7 and 12/12 hits | works with a fresh cache |

A hit always went with 17 ms more in device creation (171–177 vs 154–158 ms)
whenever the cache file was large (4.5 MB), so the driver decides during
device creation, probably whether it loads the file. Which state makes it
skip is not found: copies of only this program's file gave 7/7 hits once
and 4/16 later; bisecting by the other files gave contradictory results.
Hypothesis, not tested: lookups degrade as the file collects entries (many
shader variants were compiled here on 12-01).

For judging: start a GPU entry from an empty cache (move `~/.cache/nvidia`
aside, or give it its own `__GL_SHADER_DISK_CACHE_PATH`). Then only the
first timed run compiles, and the median of 3 hides it. (Corrected in 12e:
in the judge's order the second run compiled again in 4 of 6 trials, and
the median was a compiling run in 5 of 6.)

**Teardown.** From the end of training to exit took ~125 ms. Of that,
validation inference and the write take ~2 ms; the rest is the GPU context.
6 runs each:

| variant | end of training to exit |
|:--|--:|
| as before (device dropped at the end of `train`) | 125–128 ms |
| `_exit(0)` after the write, device dropped as before | 124–129 ms |
| instance, adapter, device, queue `mem::forget`-ed, normal exit | 117–121 ms |
| both | 54–56 ms |

The driver's teardown runs either when the device drops or in the exit
handlers; only skipping both helps. The remaining ~44 ms after the write
(CPU version: ~5 ms) is presumably the kernel reclaiming the context, and a
process cannot skip that without detaching from its own exit. Kept
(`366a34b`): `gpu.rs` keeps the device, and both commands end with
`exit_now()` after training on the GPU. Check mode has to as well: with the
device kept and a normal exit it segfaulted once in two runs; after the
change 12/12 checks and 8/8 runs exit 0 with output identical to before.

Whole run now 684–690 ms with a cache hit (3 runs), 860–873 ms with a miss.
Loading the input takes ~6 ms, so starting the device in parallel with it
would save at most that; not done.

**Own cache folder (2026-12-03).** `gpu.rs` now sets
`__GL_SHADER_DISK_CACHE_PATH` to `shader-cache/` next to the binary unless it
is already set, and creates the folder first: the driver does not create it,
and without it caches nothing (16/16 misses, device creation ~40 ms slower).
From an empty folder: 2 compiling runs, then 14/14 and 6/6 hits, whole run
662–691 ms, output identical. Not faster than a hit, only no misses; with 3
timed runs from an empty folder the median is still a compiling run unless
`build.sh` fills the cache, which needs data-independent shader constants and
is the judge's call (section 10).

**Device creation, split (2026-12-03).** Instance ~49 ms (loader and the
NVIDIA driver), adapter ~1.5 ms, device 108–109 or 125–128 ms (half the
runs each). The two modes come from wgpu's only default release flag,
`VALIDATION_INDIRECT_CALL`, which builds an internal pipeline at device
creation; this program uses no indirect dispatch. With
`InstanceFlags::empty()`, 8 interleaved runs each: device 106–108 ms every
run, whole run median 675 -> 665 ms, output identical. Kept. Whole run now
661–668 ms (8 runs): load ~6, instance ~49, device ~107, pipelines ~15,
training ~437, inference and write ~2, exit ~44.

### 12e. Why the driver's cache misses, and a pipeline cache of our own (2026-12-03)

**The judged case.** In the judge's order (empty cache folder, `check`,
then 3 timed runs), 6 trials with the overnight build: run 1 always
compiles (new shader), runs 2 and 3 hit in 4 of 12, and the median of the
3 runs was a compiling run in 5 of 6 trials. A miss costs ~465 ms in the
pipelines phase, a hit ~18 ms.

**What the driver does with its cache files.** No strace on the Orin, so a
small `LD_PRELOAD` library logged the C library calls on the `GLCache`
files, with the caller's address. During device creation,
`libnvidia-eglcore.so.540.5.0` opens `<hash>.toc` (the index) and `.bin`
(the entries) with `fopen`, takes a `lockf` lock and reads the whole index.
On a miss it appends the entry to `.bin` and a record to `.toc`, each
followed by `fflush`, so `_exit` loses nothing. The index is a 32-byte
header (`CDVN`, version `0x00040000`, two hashes) followed by fixed-size
records, but in one of two layouts:

| layout | record | call sites in the library |
|:--|:--|:--|
| A | 16-byte key, u32 offset, u32 size (24 bytes) | reads `+0x10261a0`…, writes `+0x1026150`, `+0x1028928`… |
| B | 16-byte key, u64 offset, u64 size (32 bytes) | reads `+0x1026090`…`+0x1027400` |

Each process uses one of them throughout: 9 A and 16 B in 25 processes,
in no visible order (A A B A A B B A B B A A B; B B A B A B B B B B B B).
A process reads every record at its own stride from byte 32, so it finds
an entry only if that entry was written in its layout at an offset that
is a multiple of its record size. A hex dump of an index showed both: two
A records (check's pipelines) and then four B records (run 1's and run 2's,
the same two keys twice), which neither layout can read in step.

This explains each earlier observation:

- **The judged case:** check writes two records in one layout; run 1
  compiles and appends two in its own; run 2 hits only if its layout
  matches run 1's and run 1's records landed on its stride (two A records
  are 48 bytes, not a multiple of 32, so a B run after an A check is
  unreadable to everyone).
- **"2 misses, then every run hits" from an empty folder (12d):** stable
  once the run's entries exist in both layouts at aligned offsets: four A
  records are 96 bytes, also three B records.
- **The same cache snapshot gave hits and misses (12d):** the reader's
  layout decides, not the file.
- **The cache folder kept growing, and some hits were slow:** a process
  that cannot find an entry in its layout appends it again, even when the
  pipeline came from elsewhere. Hits that appended 20,822 or 67,904 bytes
  took ~25 and ~35 ms, hits that wrote nothing ~18 ms (8 runs).

Why the driver picks one layout or the other was not found. HYPOTHESIS:
uninitialized state or a race inside the driver; not tested.

**Change.** Vulkan's own pipeline cache, through wgpu
(`Features::PIPELINE_CACHE`, which wgpu offers on every Vulkan device):
`gpu.rs` reads `shader-cache/wgpu_pipeline_cache_vulkan_<vendor>_<device>`
next to the binary into a `PipelineCache`, creates both pipelines with it,
and writes `get_data()` back only when it changed (something was
compiled), through a temporary file renamed over the old one. The driver's
disk cache is turned off (`__GL_SHADER_DISK_CACHE=0`, unless already set).
wgpu checks the file's header (adapter, the driver's pipeline cache UUID,
data size) and starts empty if it does not match. Tested: a file truncated
to 1,000 bytes gave one compile, was rewritten, and the next run hit, with
the same output.

**Evidence.**

- Judge's order, 6 trials: runs 2 and 3 hit in 12 of 12, against 4 of 12
  before; buffers and pipelines 18.1–21.3 ms in those runs.
- Same, with our cache but the driver's still on: 12 of 12 hits, but
  18–33 ms (the driver re-appending entries, as above); with it off,
  18.5–21.8 ms.
- Whole run, judge's order emulated (empty folder, `check` untimed, then
  `bash run.sh` timed 3 times from outside), 8 trials interleaved with the
  overnight build; median of the 3 runs per trial:

  | build | per trial (ms) | median | trials with a hit median |
  |:--|:--|--:|:--|
  | overnight (`72d4830`) | 468, 875, 879, 879, 902, 902, 912, 915 | 890 | 1 of 8 |
  | pipeline cache | 429, 435, 440, 460, 464, 466, 468, 470 | 462 | 8 of 8 |

  Both builds got ~35 ms slower during these 16 trials: device creation
  ~158 -> ~175 ms and buffers ~7 -> ~25 ms, in both alike, gone after the
  next rebuild. Cause not found (HYPOTHESIS: memory and page-cache state;
  not tested).
- In all tests of the final build, 40 of 40 runs after the first compile
  hit.
- Run output and check output in both modes byte-identical to before.

A run with a hit now: device ~157 ms (instance included), grouping ~3,
shader module ~5, buffers ~7, pipelines ~4, training ~194, then inference,
write and exit.

**What remains.** The first run after a build still compiles (~470 ms);
the median of 3 hides it, and warming the cache in `build.sh` stays the
judge's call (section 10). The file keeps every pipeline it has seen (each
new shader variant adds ~65 KB) until `shader-cache/` is deleted.

## 13. GPU training, overnight loop (2026-12-03)

**The GPU.** The board is a Jetson Orin Nano Super developer kit
(`/proc/device-tree/model`): 8 SMs (compute capability 8.7), 168 KB of
shared memory per SM, 64K registers and 1536 threads per SM, 2 MB L2
(CUDA `cudaGetDeviceProperties`). The GPU clock is fixed at 612 MHz by the
power mode (devfreq min = max = 612 MHz); not touched. A batch is 64
samples, so `samples` launches 64 workgroups of 128 threads.

**How many workgroups run at once.** Timing hack (not committed):
dispatch only the first n workgroups of each batch. Training time:

| n | 1 | 8 | 24 | 32 | 33 | 40 | 48 | 64 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| training (ms) | 231 | 236 | 238 | 240 | 406 | 421 | 427 | 437 |

Up to 32 workgroups cost the same as one; the 33rd starts a second wave.
So 4 workgroups fit on an SM, and each batch ran in two waves: 32, then 32.
Each workgroup holds ~22.4 KB of workgroup memory.

### 13.1 Workgroup arrays sized by the most groups of a sample

`group_weight` and `group_train` were sized for NI + 1 = 65 groups; a
sample here has at most 17 (16 pixel values that fire, plus the bias).
gpu.rs now passes `MAX_GROUPS` (computed from the Grouping, like the other
offsets), and the arrays use it: ~22.4 -> ~15.5 KB per workgroup.

- **Why faster:** 6 workgroups fit on an SM instead of 4, so a batch runs as
  48 + 16 instead of 32 + 32.
- **Evidence that shared memory was the limit:** only the array sizes
  changed, and the step in the table above moved from 32/33 to 48/52
  (n = 48: 251 ms; n = 52: 421 ms). Registers or threads would not move it.
  The steps (4 at 22.4 KB, 6 at ~15.5 KB) fit a ~100 KB shared-memory
  carveout per SM (inferred, not read from the driver).
- **Numbers:** training 436.9 -> 432.1 ms (median of 8 interleaved runs
  each; ranges 436.6–437.6 and 431.9–432.2). Output byte-identical; check
  passes in both modes with identical output.
- **Next:** all 64 at once needs 8 per SM, about <= 11.5 KB per workgroup.

### 13.2 No error history in workgroup memory: one wave per batch

The 32 steps stored every neuron's error at every step (32 x 42 floats,
5.25 KB) for the energy and the eligibility. The errors follow from the
spikes alone: each step moves a neuron's error ALPHA of the way to
desired - actual (hidden: representation spike - prediction spike;
output: teacher - output spike). So the steps now keep only the
prediction neurons' and the outputs' spike bits (one u32 per neuron,
168 B), and `errors_from_spikes` recomputes a neuron's 32 errors where the
eligibility needs them. Each step's squared errors (the energy) are added
during the steps by the last lane, which no layer uses, in the same order
as before. ~15.5 -> ~10.4 KB per workgroup.

- **Why faster:** 8 workgroups fit on an SM, so all 64 samples of a batch
  run in one wave instead of 48 + 16.
- **Evidence:** a throwaway shader with the history arrays shrunk to 32
  entries (wrong results, same memory) already gave 265 ms with no step
  at n = 57; the real version's wave test has no step anywhere:

| n | 1 | 16 | 32 | 33 | 48 | 49 | 56 | 57 | 64 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| training (ms) | 243 | 249 | 252 | 257 | 266 | 268 | 271 | 273 | 278 |

- **Numbers:** training 432.0 -> 277.4 ms (median of 8 interleaved runs
  each; ranges 431.9–432.3 and 277.3–277.8). Run output byte-identical,
  check output identical in both modes (energy included).
- **Cost:** one sample alone went from ~231 to 243 ms (n = 1): recomputing
  lengthens each sample's own path. The rise from 243 to 278 ms as n grows
  is HYPOTHESIS: 8 workgroups (32 warps) sharing an SM's 4 schedulers.

### 13.3 Where the time goes now, and floors

Each part removed in turn from 5602212 (277.5 ms; 3 runs each, spread
< 0.5 ms; wrong results, timing only). Caveat found later (13.7): removing
the setup or the steps also changes how many neurons spike, so those two
rows include side effects on the later parts:

| removed | training (ms) | saving |
|:--|--:|--:|
| summing the group weights (setup) | 256.3 | 21 |
| the 32 steps | 109.2 | 168 |
| eligibility | 236.3 | 41 |
| gradient writes | 267.0 | 10 |
| `update` kernel | 252.6 | 25 |
| both kernels empty (3,400 dispatches only) | 12.6 | |

Synthetic kernels with the same dispatches and barriers but trivial work:

| kernel | training (ms) |
|:--|--:|
| 32 trivial steps, no barrier | 24.2 |
| 1 barrier per step | 33.1 |
| 2 barriers per step (the real structure) | 38.7 |
| same + the real `update` | 61.7 |
| 2 barriers + an output phase like the real one (32-iteration loop) | 92.2 |

A step of the real kernel costs ~3.1 us (~1900 GPU cycles at 612 MHz); a
barrier ~0.17 us. 38.7 ms is the floor of any kernel with this structure
(two dispatches per batch, one workgroup per sample, two barriers per
step); the output phase's loop alone costs about as much (~53 ms).

### 13.4 `update`: loads issued 8 at a time, the energy on its own thread

Each `update` thread adds one parameter's 64 gradients in sample order, and
thread 0 first added the 64 energies, so it finished last. Now the loads
go 8 at a time into registers before the 8 adds (same order, so the same
sums), and thread P adds the energies.

- **Numbers:** training 277.3 -> 272.9 ms (median of 8 interleaved runs;
  ranges 277.2–277.9 and 272.5–273.2). Output byte-identical; check
  identical in both modes.
- **Which part:** energy thread only: 276.3–276.7 ms (~0.8 ms); plus the
  batched loads: 272.4–273.3 (~4 ms); 16 at a time instead of 8:
  271.9–272.7 (not clearly better). So waiting on load latency was a small
  part of `update`'s ~23 ms; the rest is not explained yet (HYPOTHESIS:
  reading 617 KB of gradients per batch, and the idle gap between the two
  dispatches).

### 13.5 Output charge from a subgroup ballot of the hidden spikes

The output layer's charge adds weight_1's rows of the hidden neurons that
spiked. Each output lane tested all 32 `hidden_spikes` entries. The hidden
neurons are lanes 0–31, one subgroup of 32 lanes on NVIDIA, so one
`subgroupBallot` gives the step's spikes as a bit mask, and the output
lanes (0–9) are in the same subgroup and keep it in a register. They now
loop over the set bits only, in the same order. gpu.rs turns this on when
the hidden and output layers each fit in 32 lanes and the adapter's
subgroup size is exactly 32 (requesting `Features::SUBGROUP`); otherwise
`ballot()` is a stub and the loop tests every neuron as before.
`PCSNN_GPU_INFO=1` prints which.

- **Numbers:** training 272.6 -> 268.3 ms (median of 8 interleaved runs;
  ranges 272.4–273.0 and 268.0–268.8). Output byte-identical (which also
  confirms ballot bit j comes from lane j); check identical in both modes.
- **Why, from three versions of the loop:** add `select(0, w, bit)` for all
  32 neurons: 292 ms; test each of 32 and add the spiking ones (before):
  272.6; loop over the ballot's set bits: 268.3. The time follows how many
  loads and adds run, not the number of branches.
- **Not the bottleneck (tested):** the energy lane's sums in the same
  phases: removing them saves ~5.7 ms in total (hidden part ~1.6). The
  output loop still costs ~21 ms (removing it, wrong results: 247 ms).

### 13.6 Each neuron's state in registers

During the 32 steps, lane j is hidden neuron j and lane o is output o, and
each read and wrote its own neuron's potentials, error, feedback and spike
trains in workgroup memory every step. Only that lane ever reads them, so
they now live in registers; workgroup memory gets only what other lanes
read (each step's errors for the energy lane, `sent`, the slopes, and the
spike trains once after the loop). gpu.rs asserts NH, NO <= WG.

- **Numbers:** training 268.3 -> 258.1 ms (median of 8 interleaved runs;
  ranges 268.1–268.9 and 258.0–258.6). Output byte-identical; check
  identical in both modes.
- **Why (tested):** with one workgroup per batch (n = 1, the per-sample
  path alone) the time drops by the same ~9 ms (220.0 -> 210.9) as with
  all 64, so the saving is on each sample's own chain of dependent steps:
  fewer workgroup-memory loads and stores per step.
- **Not kept:** lane j's row of weight_1 in registers for the feedback
  (2.5 ms slower). Odd and unexplained: leaving that row's unused fill loop
  in the source made the kernel 1.6 ms faster still (256.4–256.9 vs
  258.1–258.9, interleaved), though it does nothing; presumably the
  driver's compiler schedules differently. Not kept, since it is not
  understood.

### 13.7 Group weights summed one lane per group and column

Each sample's group weights (the sum of each group's weight_0 rows) were
summed by 32 lanes, one per column, each walking all ~65 members of the
sample. gpu.rs now also uploads the members sorted by group (inputs in
order within a group) with each group's start, and one lane per group and
column adds just that group's ~4 rows in a register. Same order within a
group, so the same sums.

- **Numbers:** training 258.2 -> 255.3 ms (median of 8 interleaved runs;
  ranges 258.1–258.5 and 255.2–255.6). Output byte-identical; check
  identical in both modes.
- **Measuring the setup without side effects:** removing the sum from the
  full kernel (13.3) also zeroes the group weights, so fewer neurons spike
  and the steps get cheaper too; that overstated the sum (~49 ms). A
  setup-only kernel (the real setup, then return) has no such effect:

| setup-only kernel | 64 per batch (ms) | 1 per batch (ms) |
|:--|--:|--:|
| old sum | 39.7 | 41.8 |
| old, sum removed | 28.4 | 30.6 |
| new sum | 38.1 | 43.4 |
| new, sum removed | 28.3 | 30.4 |

  The sum costs ~11 ms; the new one ~9.8 ms with 64 workgroups per batch,
  but one sample alone takes longer (13.0 vs 11.2 ms). So the gain is
  throughput, not one sample's chain (HYPOTHESIS: the work is spread over
  4 warps instead of 1 while 8 workgroups share each SM).

### 13.8 Profile by cutting the kernel short, and a negative result

The kernel returns early at a cut point (it still writes a value, so
nothing is optimized away); everything before the cut runs exactly as in
the full kernel, unlike removing a part (13.7). `update` is trivial except
in the last row. b7dd113, 3 runs each (spread <= 0.3 ms):

| up to | 64 per batch (ms) | part | 1 per batch (ms) | part |
|:--|--:|--:|--:|--:|
| dispatches only | 12.6 | 12.6 | 10.6 | 10.6 |
| setup | 38.0 | 25.4 | 43.4 | 32.8 |
| the 32 steps | 186.3 | 148.3 | 168.8 | 125.4 |
| eligibility | 223.2 | 36.9 | 195.0 | 26.2 |
| gradient writes, energy | 232.3 | 9.1 | 202.3 | 7.3 |
| real `update` | 255.3 | 23.0 | 211.7 | 9.4 |

The steps are 58% of training; their bare skeleton (two barriers per
step, trivial work, 13.3) is 26 of those 148 ms.

**Not kept: steps without workgroup barriers.** With the hidden and output
layers in one 32-lane subgroup, everything the steps pass between lanes
can go by subgroup operations (`sent` by `subgroupShuffle`, the energy by
42 shuffles in the original order), so the barriers can go. Bit-identical,
energy included, but slower:

| variant | 64 per batch (ms) | 1 per batch (ms) |
|:--|--:|--:|
| with barriers (b7dd113) | 255.5 | 211.6 |
| no barriers, energy by shuffles | 381.2 | 218.7 |
| no barriers, no energy (timing only) | 267.5 | 198.5 |
| same, only warp 0 runs the steps | 273.8 | 238.2 |

Without barriers one sample's chain is 13 ms shorter, but with 64 per
batch it is slower. HYPOTHESES (not tested): the other three warps of each
workgroup no longer sleep at the barriers and compete for issue slots, and
the 42 shuffles per step for the energy are expensive. Why restricting the
steps to warp 0 is slower still is not known.

**Not kept either: the hidden slope off the steps' path.** Each step
computes the prediction neuron's surrogate slope (with a division) only
for the eligibility. Storing the potential instead and computing the
slope where the eligibility reads it: 255.2 -> 258.9 ms (the division
lands on the eligibility's 32-step backward chain); in one parallel pass
after the steps: 255.2 -> 258.1 ms. Output identical in both. So the
division costs nothing measurable inside the steps (HYPOTHESIS: hidden
behind the barrier wait).

### 13.9 Gradients written per group; `update` expands them

Each sample wrote 2,410 gradient values per batch, but its 65 x 32
weight_0 rows are copies of at most 17 group rows (an input's row is minus
its group's credit; inputs that never fire have zeros). Now a sample
writes its group rows, layer 1's gradient and each input's group (as a
float, -1 for none): 939 values. `update` expands them: for weight_0 row
i it looks up input i's group in each sample. A warp covers one row, so
the lookups agree across it. The 8 samples' groups are loaded first, then
the 8 rows (an in-bounds `select` instead of a branch), then the adds in
sample order: the same sums.

- **Numbers:** training 255.3 -> 248.6 ms (median of 8 interleaved runs;
  ranges 255.2–255.5 and 248.4–248.8). Output byte-identical; check
  identical in both modes.
- **Where (cut profile, as 13.8):** gradient writes and energy 9.1 -> ~0
  ms; `update` 23.0 -> 26.2 ms (two dependent loads per sample instead of
  one). Net ~6 ms.
- **First try, not kept:** the same with a branch per sample (skip inputs
  without a group) and each row loaded right after its group: 284.2 ms.
  Fewer bytes but slower, so `update` is not limited by bytes read; the
  remaining HYPOTHESIS for its ~23-26 ms is the latency of its loads and
  the gap between the two dispatches.

### 13.10 `update` loads 16 samples at a time

With the group lookup (13.9) each sample costs `update` two dependent
loads, so the batches of loads matter more: 16 at a time instead of 8.

- **Numbers:** training 248.4 -> 245.8 ms (median of 8 interleaved runs;
  ranges 248.3–248.6 and 245.8–246.0). Output byte-identical; check
  identical in both modes.
- **Test:** 8 / 16 / 32 at a time, 4 runs each: 248.3–248.7 /
  245.9–246.0 / 245.9–246.0. Halving the number of load rounds helps;
  beyond 16 something else limits `update` (not identified).

### 13.11 Hidden charge: only the mask words in use

Finer cut profile of 2d42db0 (64 per batch | 1 per batch, ms): setup
copies 13.2 | 16.4, input-to-group table 1.8 | 2.6, group-weight sum
10.5 | 13.8; steps 148.0 | 125.4; eligibility: reverse column pass
6.7 | 3.8, group row sums 14.4 | 11.9, layer-1 row sums 15.6 | 9.9.

The CPU's firing masks are u64 words, uploaded as two u32, and each step's
hidden charge looped over both. With at most 32 groups (17 here) the high
half is always zero, so each hidden lane did one extra workgroup-memory
load and loop turn per step. Now it loops over (groups + 31) / 32 words.

- **Numbers:** training 245.7 -> 237.9 ms (median of 8 interleaved runs;
  ranges 245.7–245.9 and 237.8–237.9). Output byte-identical; check
  identical in both modes.
- **Why (tested):** one sample per batch drops by the same ~8 ms
  (200.9 -> 192.8), so it is the per-step chain: one load and one loop
  turn per step, ~0.15 us (~90 GPU cycles) each, x 32 steps x 1700
  batches.

### 13.12 Setup: sample-independent copies first

`weight_1`'s copy and the input-to-group table's reset do not depend on
the sample, but came after the loads that wait for the sample's offsets
(row -> its groups -> their trains and masks). Moved first, their loads go
out while the offsets are on their way.

- **Numbers:** training 237.9 -> 237.3 ms (median of 8 interleaved runs;
  ranges 237.8–238.0 and 237.3–237.4). Output byte-identical; check
  identical in both modes.
- **Test:** the setup cut short after the copies, one sample per batch:
  26.9 -> 26.4 ms (64 per batch: 25.9 -> 25.8). The copy phase as a whole
  still costs ~13 ms over empty kernels; most of that is not explained yet.

### 13.13 The input charges computed before the steps

A hidden neuron's input charge at step t is the sum of the weights of the
groups that fire at t. It depends only on the setup (the group weights
and the groups' spike trains), not on the neurons, yet each step computed
it on the critical path: a loop over the firing groups with one dependent
workgroup-memory load each (~4.6 per step). Now all 32 x 32 charges are
computed before the steps, and a step reads its charge with one load.

They go into `hidden_slope`, which step t then overwrites with its slope
(same lane, same index), so workgroup memory does not grow and all 64
samples still run in one wave. Lane (column j, r) takes steps r, r + 4,
r + 8, ... and goes through the groups once in order: each group's weight
is loaded once and added to the 8 steps' sums where its spike train has a
spike (adding 0 to the others changes nothing, as the sums start at +0).
Each sum gets the same terms in the same order as before. The CPU's
per-step firing masks are no longer needed and no longer uploaded.

- **Numbers:** training 237.3 -> 210.9 ms (median of 8 interleaved runs;
  ranges 237.2–237.3 and 210.8–211.0). Output byte-identical; check
  identical in both modes.
- **Where (kernel cut short after setup and after the steps; 64 per batch
  | 1 per batch, ms):**

| version | setup | 32 steps |
|:--|--:|--:|
| charges in the steps (before) | 37.9 \| 42.9 | 139.4 \| 116.1 |
| charges before, one (t, j) per loop over the firing groups | 59.7 \| 60.7 | 92.8 \| 72.7 |
| charges before, groups in order, 8 steps per lane (kept) | 49.5 \| 44.0 | 96.9 \| 74.0 |

  The steps lose ~42 ms either way. The first version (training 216.9
  ms) spent ~22 ms computing the charges, each lane walking 8 loops of
  dependent loads; going through the groups once with 8 independent sums
  per lane costs ~1 ms for one sample alone and ~12 ms with 64 per batch.

### 13.14 Eligibility row sums: one load per step, independent sums

After the reverse pass, each gradient row is the sum of its column's
influences at the row's spike times (layer 0: a group's train; layer 1: a
hidden neuron's train, or every step for the bias). Each (row, column)
walked its spike times, one dependent workgroup-memory load per spike.
Now a lane takes one column and a few rows (layer 0: 4 lanes per column,
up to 5 groups each; layer 1: 12 lanes per output, up to 3 rows each),
loads each step's influence once and adds it to the rows that spiked at
that step. Same terms in the same order per sum (adding 0 elsewhere
changes nothing), so the same gradients; reverse mode only (the causal
eligibility is unchanged).

- **Numbers:** training 210.9 -> 199.1 ms (median of 8 interleaved runs;
  ranges 210.8–211.0 and 198.9–199.2). Output byte-identical; check
  identical in both modes.
- **Where (cut after the reverse column pass vs after the row sums):** the
  row sums take 31.3 -> 21.5 ms with 64 per batch, 23.2 -> 5.0 ms for one
  sample alone. One sample's chain is far shorter; with 64 per batch the
  extra adds (every step for every row) cost some of it back (HYPOTHESIS:
  arithmetic throughput with 8 workgroups per SM).

### 13.15 Profile after 13.14, and three more negative results

Kernel cut short after each part (dff4a07; 64 per batch | 1 per batch,
ms): setup copies 11.4 | 13.7, input-to-group table 1.8 | 2.3,
group-weight sum 10.3 | 13.8, charges 13.4 | 3.6; the 32 steps 97.0 |
74.0; reverse column pass 7.7 | 3.3, row sums 21.5 | 4.9; gradient
writes and energy 2.4 | 1.8; `update` 20.9 | 9.5. Training 199.0 | 137.5.
The parts that differ most between 64 per batch and one (charges, row
sums, `update`) are those that do many independent operations, so with
8 workgroups per SM they are limited by throughput, not by one sample's
chain (HYPOTHESIS for `update`, whose cause is not known).

Not kept (output identical in all three):

| change | training (ms) |
|:--|--:|
| baseline (dff4a07) | 199.0 |
| no zero-initialization of workgroup memory (`zero_initialize_workgroup_memory: false`; every array is written before it is read) | 200.4 |
| row sums visit only the steps where one of the lane's rows spiked (bit loop): layer 1 only / both layers | 203.2 / 214.2 |
| `update` tiled: a workgroup loads all samples' values of 32 parameters into workgroup memory at once, then 32 threads add them in order: loading all candidates and selecting / branching per tile | 214.1 / 204.7 |

Later, also not kept (output identical): charges and row sums as
`fma(f32(bit), w, sum)` instead of `select` + add (charges / rows / both:
205.4 / 210.0 / 216.1 ms; the int-to-float conversion costs more than the
select); `weight_1` and `sent` padded to vec4 so the feedback loads 6
vectors instead of 20 scalars (210.4 ms; the output charge then reads
single components by index); workgroups of 64 or 96 lanes instead of 128
(64: ~8 ms slower, 96: the same, measured against the same baseline).

Why turning off the zeroing is slower is not known (presumably the
driver's compiler). Bit loops lose to the dense select loops in the row
sums, as in 13.5 they won in the output charge: there the bits are few
per step; here a lane's rows together spike in most steps.

### 13.16 The energy only in the last batch

`train` returns the last batch's mean PC energy (check writes it; run
writes none), but every batch computed it: the energy lane's sums during
the 32 steps, the per-step errors published for it, each sample's total
and `update`'s mean. A fourth field in each batch's uniform slot marks the
last batch, and only that batch computes the energy. Training does not
depend on the energy, so nothing else changes.

- **Numbers:** training 199.0 -> 194.9 ms (median of 8 interleaved runs;
  ranges 198.9–199.1 and 194.9–195.1). Output byte-identical; check
  (one batch, so the last) identical in both modes, energy included.
- **Test:** the same shader with the flag forced on for every batch:
  199.0 ms (4 runs, 199.0–199.1), so the gain is the skipped work, not a
  change in the generated code.

### 13.17 `weight_1` with an odd row stride (bank conflicts)

Workgroup memory has 32 banks of 4 bytes. In the feedback, hidden lane j
reads row j of `weight_1`; with the row stride NO = 10 the 32 lanes' reads
fell into only 16 banks, two lanes per bank, so each of the 10 reads per
step was served twice. The rows are now stored with stride NO | 1 = 11
(132 bytes more), one lane per bank. Same values, same order.

- **Numbers:** training 194.9 -> 194.3 ms (median of 8 interleaved runs;
  ranges 194.8–195.0 and 194.2–194.3). Output byte-identical; check
  identical in both modes.
- **Test (4 runs each, all identical output):** the time follows the
  number of lanes per bank:

| row stride | lanes per bank | training (ms) |
|:--|--:|--:|
| 11 or 13 | 1 | 194.0–194.4 |
| 10 (before) | 2 | 194.8–195.0 |
| 12 | 4 | 195.4–195.5 |
| 16 | 16 | 214.9–215.0 |

### 13.18 Summary of the overnight loop, and the shader compile time

Training phase on the Orin Nano Super (median of 8 interleaved runs at each
step; every kept step byte-identical output, so validation is unchanged
from the start):

| step | change | training (ms) |
|:--|:--|--:|
| start (6e1f5d5) | | 436.9 |
| 13.1 | workgroup arrays sized by the most groups (6 instead of 4 workgroups per SM) | 432.1 |
| 13.2 | errors recomputed from spike bits: 8 per SM, one wave per batch | 277.4 |
| 13.4 | `update` loads 8 at a time, energy on its own thread | 272.9 |
| 13.5 | output charge over a subgroup ballot of the hidden spikes | 268.3 |
| 13.6 | each neuron's state in registers | 258.1 |
| 13.7 | group weights summed one lane per group and column | 255.3 |
| 13.9 | gradients written per group, `update` expands them | 248.6 |
| 13.10 | `update` loads 16 at a time | 245.8 |
| 13.11 | hidden charge over the mask words in use only | 237.9 |
| 13.12 | sample-independent copies first | 237.3 |
| 13.13 | input charges computed before the steps | 210.9 |
| 13.14 | eligibility row sums: one load per step, independent sums | 199.1 |
| 13.16 | energy only in the last batch | 194.9 |
| 13.17 | `weight_1` with an odd row stride (bank conflicts) | 194.3 |

Training -55%. Floors (13.3): 3,400 empty dispatches 12.6 ms; the same
structure with trivial steps (two barriers each) 38.7 ms. The loop stopped
at 5x that skeleton: the ideas left were small (< 2%), changed the
summation order (rounding), or were judged too risky (one persistent
kernel with a software grid barrier would need all 64 workgroups resident
at once, with no forward-progress guarantee in Vulkan).

**Shader compile time (open, matters for judging).** The morning after,
the driver's shader cache missed in most runs again, for yesterday's build
as well (6e1f5d5, fresh cache folder: 4 misses in the first 6 runs), so
the misses are not caused by these changes; the cause is still unknown
(12d). But a miss now costs more: building the pipelines took 467–471 ms
for this shader (4 misses) against 240–261 ms for 6e1f5d5's (4 misses);
with a hit, 18 ms against 15 ms. Device creation is unchanged (~160 ms
including the instance). A cache folder that has collected many shader
versions (as during this loop) also adds ~45 ms to device creation. So
with a cache hit the whole run is ~430 ms (load ~6, instance and device
~160, pipelines ~18, training ~194, exit ~55); with a miss, ~450 ms more,
which nearly cancels the training gain in a cold run. Whether `build.sh`
may warm the cache (section 10) is the judge's decision.

Later the same day the misses were explained and worked around (12e):
the driver's index is written in one of two record layouts, picked per
process; with a pipeline cache of our own, every run after the first hit
(40 of 40 tested), and the judged median went from ~890 to ~460 ms.


## 14. CPU, loop (2026-12-03)

Same Orin, scratch copies `r3/c1` (HEAD) and `r3/cx` (experiment), the
default CPU build, the binary run directly. Each step: 1-thread time
(`PCSNN_THREADS=1`, ~0.5% run to run) and `perf stat` instruction counts
as the mechanism evidence, 6-thread whole runs interleaved with HEAD
(16 or 32 rounds; 6 threads vary by a few ms with rare 20–30 ms stalls),
run output and check output in both modes byte-identical, and
`cargo test --release` on the Orin. (`/usr/bin/perf` is a wrapper that
fails on this kernel; `/usr/lib/linux-tools-5.15.0-202/perf` works.)

**Start (`9c39043`).** 1 thread 1304 ms (1301–1308), 5.118 G
instructions, IPC 2.64; 6 threads median 265.5 ms (mean 268.9, range
263–301, 16 runs). Run md5 `d00939d4`, check `83b63dc0` (reverse) and
`d9fc0c1b` (causal).

**Floors**, from a patched copy (not committed):

| variant | 6 threads | 1 thread |
|:--|--:|--:|
| no training (process start, parse, grouping, predict, write, exit) | 15 ms | 17 ms |
| skeleton: same threads, chunks, reduction and SGD, no per-sample work | 66 ms | 62 ms |
| full run | 265.5 ms | 1304 ms |

The skeleton costs ~26 µs a batch and barely gains from threads (the
reduction runs under one lock, then the SGD step); in a real run most of it
overlaps the samples. Per-sample compute is (1304 − 62) / 6 = 207 ms on 6
threads, so with every bit of structure hidden the run would take ~222 ms.
Within the compute, the exact surrogate divides need ~146 ms on 1 thread
(section 12), ~24 ms on 6.

**Profile (1 thread, by the line in `loss_and_gradients` each sample's
call chain goes through):** hidden step (`neon::hidden_block`) 29%,
output step 14%, layer-0 row sums 10%, reverse pass 8%, feedback 8%,
layer-1 rows 4%, group weight sums 4%, reduction ~3%, `memset` 2%, PC
energy 2%. No single large part is left; the steps below take the parts
that can go without changing any result.

### 14.1 The PC energy only in the last batch

`train` reports only the last batch's mean energy (and only `check` prints
it), but every sample summed the squares of its 1,408 recorded errors.
`loss_and_gradients` now takes `with_energy`, set only for the last batch;
the last batch's energy is computed exactly as before.

- 1 thread, 5 interleaved runs each: 1304 -> 1278 ms (ranges 1298–1309 and
  1274–1282); instructions 5.118 -> 4.996 G (−122 M, the removed loop's
  share). The 26 ms saved match the energy's 1.9% of the profile.
- 6 threads, 32 interleaved rounds: median 265.5 -> 262.0 ms, mean 266.3
  -> 264.2, faster in 22 of 32; about the 26 / 6 ≈ 4 ms the 1-thread
  saving predicts, close to the run-to-run spread.
- Output and check (both modes) byte-identical; tests pass.

### 14.2 Where the rest goes, and three changes not kept

**Per-batch timestamps** (a patched copy, not committed): a typical
6-thread training phase of ~250 ms is ~240 ms of parallel phase (batch
open to its last chunk ready; the threads' busy time divided by 6 is 213.5
ms, per batch 141 µs at p50 and 145 µs at p90), then 6.3 ms from the last
chunk ready until every chunk is added, 4.4 ms of SGD steps and 0.1 ms to
open the next batch. On 1 thread the same last adds take 1.5 ms and the SGD
steps 4.2 ms. The threads' busy time is 1281 thread-ms on 6 threads
against 1220 ms on 1 (+5%).

Not kept (output byte-identical in all of them):

| change | result |
|:--|:--|
| SGD multiplying by 1 / scale when scale is a power of two (2048 for 64 samples; bitwise the same) | SGD on 1 thread 4.2 -> 1.6 ms, on 6 threads 4.4 -> 4.5 ms: no gain where it counts |
| software prefetch (`prfm`) of the chunk results, sums and weights before the last adds and the SGD step | worse: last adds 6.3 -> 9.2 ms, SGD 4.5 -> 5.1 ms |
| each step's feedback computed inside the next step's hidden pass (no store and reload; step 31's skipped) | 1 thread 1275 -> 1324–1367 ms, instructions +7–14% in three variants; vector spills to the stack 21 -> 42 |
| the parameters in stripes, each added up in chunk order under its own lock and updated as soon as it has every chunk, idle threads helping | 6 threads 262 -> 295.5 ms (6 stripes, with or without helpers), 260 -> 277.5 ms (3 stripes) |

What they show:

- The SGD step and the last adds jump as soon as a second thread exists
  (SGD 1.5 -> 4.5 ms, last adds 1.5 -> 6.3 ms from 1 to 2 threads, then flat
  to 6). HYPOTHESIS: both wait on cache lines moving between cores (the
  weights are cached by the threads that read them, the sums and chunk
  results were written by other cores), not on arithmetic; this is why the
  multiply only helps on 1 thread and why section 12b saw no change from
  it. Prefetching does not hide it.
- The hidden step is at the edge of the 32 NEON registers: keeping the
  feedback live next to the 8 charge sums and ~10 constants spills; the
  separate feedback pass with a store and a reload is cheaper.
- Splitting the reduction costs more in locks, read locks and fences per
  chunk than it saves in the tail.

### 14.3 Summary of the CPU loop

| | 1 thread | 6 threads (median) |
|:--|--:|--:|
| start (`9c39043`) | 1304 ms, 5.118 G instructions | 265.5 ms |
| 14.1 energy only in the last batch (`d012b9e`) | 1278 ms, 4.996 G | 262.0 ms |

The loop stopped after three iterations without a kept gain, with no
untested idea expected to give more than 2% (each estimated at about 1%:
spike trains from the per-step masks, skipping untouched rows in the adds,
fewer small `memset` calls, the hidden error read from its history row).
Floors: no training 15 ms; the threads, chunks, reduction and SGD with no
per-sample work 66 ms; with all of that hidden the run would take
(1278 − 62) / 6 + 15 ≈ 218 ms, so 262 ms is 1.20x of it. The rest is the
batch tail (a sample is the smallest unit of work), the reduction and SGD
waiting on other cores' cache lines, and the threads' first chunk of each
batch reading the new weights.

Not tried because they change the order of additions (rounding), for the
organizer to decide: per-thread partial sums combined at the end of each
batch (far fewer shared adds; est. 3–5%, but the result would then depend
on which thread ran which chunk unless that is fixed); other CHUNKS sizes
(results depend on them; est. ±1%); the reverse pass fused with the row
sums (rows added from step 31 down; est. 0–3%, and the hidden step's
register limit applies); the residue-sum trick for periodic input trains
(section 11, est. 1.6%).

## 15. After judging: ideas learned from the entries (2026-12-03)

Sections 12d–14 are the organizer's own work, done without looking at any
entry. After the judging (and the judge fix, `d6221c8` in the public repo)
the entries were read, and the organizer's version continues here with
ideas taken from them; each step names the entry it comes from. Same
method as section 14: 1 thread and instruction counts as the mechanism,
6 threads interleaved with HEAD, run and check output (both modes)
byte-identical, tests on the Orin.

Where the gap was, measured on the Orin (direct runs):

| | instructions, 1 thread | cycles | 1 thread | 6 threads |
|:--|--:|--:|--:|--:|
| pan-jia-cheng | 3.57 G | 1.39 G | 939 ms | 189 ms |
| brianting | 3.71 G | 1.46 G | 983 ms | 212 ms |
| organizer (`d012b9e`) | 5.00 G | 1.91 G | 1280 ms | 264 ms |

All three lose about the same to threading (6-thread time over 1-thread
time / 6: 32, 48 and 51 ms), so the gap is the work per sample.

### 15.1 Layer 0's backward pass on the active hidden neurons only (from pan-jia-cheng)

pan-jia-cheng's entry runs the backward pass only on the postsynaptic
neurons whose error is nonzero at some step. Measured here first (all
107,700 training samples): 11.85 of 32 hidden neurons and 1.47 of 10
output neurons have a nonzero error at some step; the rest keep an error of
exactly +0 (it starts at +0 and changes only when the neuron's prediction
and representation disagree), so their influence and credit are +0, and
subtracting +0 changes no gradient. 6.68 of the 8 hidden vectors hold at
least one active neuron, so skipping whole vectors would save little; the
active columns have to be packed.

Change: the NEON hidden step records the prediction's pre-reset voltage
instead of computing its surrogate slope (8 divides a step for all 32
neurons). After the forward pass, `neon::active_credit` finds the active
neurons, gathers them four to a vector, computes their slopes, the reverse
pass and every group's row sum on the packed vectors only, and spreads the
credit back to rows of 32 with zeros elsewhere. Each active column gets the
same operations in the same order as before. Paths that need every slope
(NEON in causal mode, other hidden widths) fill them from the voltages.

- 1 thread, 5 interleaved runs each: 1280 -> 1254 ms (ranges 1276–1287 and
  1253–1258); cycles 1.903 -> 1.865 G with the same instruction count.
- 6 threads, 16 interleaved rounds: median 261.0 -> 258.5 ms, mean 266.6
  -> 258.9 (HEAD had one 316 ms stall).
- Output and check (both modes) byte-identical; tests pass (including
  `neon_matches_portable`, which compares the NEON path with the portable
  one bit for bit over two epochs).

Smaller than the ~8% estimated from operation counts. Two first versions
lost: packing with 4-register table lookups (`vqtbl4q`/`vqtbx4q`, about 13
a step) made the backward pass dearer than the full-width one it replaced
(1 thread 1288 ms), and computing the slopes in a separate pass before the
reverse pass did not help (1294 ms). The kept version gathers with
single-lane loads, as pan-jia-cheng's does; pairing the lane loads to
halve their dependent inserts changed nothing (1.871 vs 1.868 G cycles).
What remains of the gap is mostly in the forward pass (about 1.28 G cycles
here against 0.98 G in pan-jia-cheng's).

### 15.2 The hidden prediction first, two samples interleaved (from pan-jia-cheng)

Two ideas from pan-jia-cheng's entry, together:

- The hidden prediction IF sees no feedback, so `neon::hidden_prepare`
  runs it for all 32 steps before the step loop: each step's input charge
  (the firing groups' rows), then the prediction, with its voltage in
  registers across steps; it records the charges, the pre-reset voltages
  and the 0/1 predictions. The step loop keeps only what the feedback
  chain needs: the representation IF, the error and the spike train
  (`neon::hidden_step`).
- With that loop shorter, two samples run side by side: their steps are
  interleaved phase by phase (hidden, hidden, output, output, feedback,
  feedback), so each sample's chain of dependent operations fills the
  other's latency. Each sample's state moved into a `SampleState` (two in
  the workspace); the backward passes run one sample after the other, so
  the gradients are added in sample order as before. An odd last sample of
  a chunk and the portable path run one at a time.

Measured:

| | instructions | cycles | 1 thread | 6 threads (median, 16 rounds) |
|:--|--:|--:|--:|--:|
| before (`c3af54f`) | 4.998 G | 1.871 G | 1253 ms (1252–1258) | 257.0 ms (mean 259.1) |
| prediction first only | 5.144 G | 1.863 G | 1250 ms (1247–1253) | |
| both | 5.254 G | 1.827 G | 1229 ms (1224–1233) | 255.0 ms (mean 255.3) |

The mechanism shows in the counts: interleaving adds instructions (the
charges and predictions are stored and loaded again) but raises IPC from
2.67 to 2.88. Output identical on the NEON and on the portable path
(`PCSNN_NEON=0`), check identical in both modes, tests pass. Smaller than
the ~6% interleaving gives pan-jia-cheng's entry (measured here: 1001 ->
939 ms on 1 thread with its `PCSNN_INTERLEAVE` switched off and on).

### 15.3 The per-step methods inlined (own finding, from the profile)

After 15.2 the profile by symbol showed `SampleState::hidden`, `output` and
`feedback` as separate functions, called for every step of every sample;
in `hidden` the hottest instructions included the register saves and
restores of a 384-byte stack frame. With `#[inline(always)]` on the three:
instructions 5.255 -> 4.972 G, cycles 1.827 -> 1.802 G, 1 thread 1227 ->
1208 ms (ranges 1222–1228 and 1205–1214). On 6 threads level within noise
(median 251.0 -> 254.0 ms in 16 rounds, 251.0 -> 250.0 in 32 more; the
1-thread gain predicts ~3 ms). Output identical on both paths, check
identical, tests pass.

### 15.4 Reading the .npz directly (from brianting and pan-jia-cheng)

Both entries read `inputs.npz` instead of the text form. numpy's `savez`
writes a zip archive of uncompressed `.npy` files, so `load_npz` finds each
file through the zip's central directory (zip64 fields handled) and copies
its values by dtype (`<f8`, `<f4`, `<i8`, `<i4`, `|b1`), rounding float64 to
Real once, where `load_text` parsed ~70,000 numbers on 6 threads. `run.sh`
and `check.sh` now pass the `.npz` (the output is still the text form);
`.txt` paths still work. A new test, `npz_matches_text`, checks that both
forms give the same arrays bit for bit (the text holds each float64's
shortest decimal, and both roundings to float32 agree on every value here).

- Same binary, only the input changed, 16 interleaved runs each: 254.0 ->
  247.9 ms (means 257.5 -> 249.8).
- Whole `bash run.sh`, timed as the judge does, 24 interleaved rounds
  against the previous build: median 254 -> 250 ms (means 258.1 -> 251.7).
- Output and check (both modes) byte-identical; tests pass.

### 15.5 Layer 1 by output column from the step masks (from pan-jia-cheng)

In `SampleState::backward` the hottest instructions were in layer 1's row
loop (`influence_rows`): for each hidden neuron, its spike bits one at a
time, each load waiting for a bit scan and a multiply to form its address,
so the loop ran at low IPC (~20% of the backward pass, ~6% of the run).
pan-jia-cheng's entry does layer 1 by output column instead, which also
needs only each step's spike mask, not per-neuron spike trains:

- The NEON hidden step no longer updates 32 spike trains every step (load,
  shift, or, store per vector); the sample keeps each step's 32-bit mask.
- `neon::output_columns`: for each output whose error left zero (1.47 of
  10 on average), a fixed 32-step loop subtracts the step's influence times
  the step's spike mask (expanded to 0.0 / 1.0 with a 16-entry nibble
  table) from all 32 hidden rows at once, and the influence from the bias.
  The loads no longer wait on each other. The per-chunk layer-1 sum is kept
  by output column and copied back once per chunk.
- These are the same subtractions in the same order as before:
  subtracting 0 * influence changes nothing (a gradient is never -0), and
  the fused multiply-subtract by an exact 1.0 rounds once like the plain
  subtraction. Paths that still need spike trains (NEON in causal mode,
  other hidden widths) build them from the masks.

| | instructions | cycles | 1 thread | whole run.sh, 6 threads (24 rounds) |
|:--|--:|--:|--:|--:|
| before (`7107dce`) | 4.938 G | 1.784 G | 1200 ms (1198–1202) | median 250.5 ms (mean 251.8) |
| after | 5.006 G | 1.700 G | 1143 ms (1140–1143) | median 242.0 ms (mean 244.5) |

Slightly more instructions, 4.7% fewer cycles: the loop the row loop
became pipelines. Output identical in reverse mode, in causal mode (full
run `77134aa3` both) and on the portable path; check identical in both
modes; tests pass.

### 15.6 Not kept: sharing out the end of each batch (after pan-jia-cheng)

pan-jia-cheng's entry ends every batch with a reduction and SGD split by
cache line across its threads. After 15.5 the per-batch timestamps
(section 14.2's instrumentation) gave, in a good 6-thread run: parallel
phase 219.6 ms against 190.3 ms of busy time / 6, then 6.6 ms of chunk
adds after the last chunk and 4.4 ms of SGD steps, both on one thread.
Two more ways to share that out, both byte-identical (every parameter
keeps its additions in chunk order; identical output at 1, 2, 3, 6 and 12
threads), both slower in whole `run.sh` runs (24 interleaved rounds):

| change | median |
|:--|--:|
| no adds while chunks run; when all are done, threads claim 128-value slices, add all chunks and take the slice's SGD step | 243.5 -> 247.0 ms |
| adds while chunks run as before; the last chunk freezes the sum, and only the chunks not yet in it plus the SGD step are split into slices | 241.0 -> 252.0 ms |

With 14.2's striped version, three designs lost against one lock and one
adder. pan-jia-cheng's entry moves much less data at the end of a batch:
each thread sums its own samples, so six partial sums are added instead
of 21 chunk results; that changes the order of additions (rounding),
which this version keeps fixed, so it is listed with the order-changing
ideas (14.3).

### 15.7 Summary, and where this version stops

Whole `bash run.sh` (6 threads, timed as the judge does, 24 interleaved
rounds in one session, no scoring between runs):

| | median | mean | range |
|:--|--:|--:|--:|
| organizer at the start of this section (`d012b9e`) | 264.5 ms | 270.5 | 263–382 |
| organizer now (`ace2168` code) | 244.0 ms | 246.4 | 241–272 |
| brianting | 214.0 ms | 215.0 | 213–219 |
| pan-jia-cheng | 190.0 ms | 201.7 | 189–292 |

Every step in this section kept the output byte-identical (run md5
`d00939d4`, check `83b63dc0` / `d9fc0c1b`), on the NEON and the portable
path and at any number of threads. On 1 thread: 1280 -> 1143 ms; the
entries take 939 (pan-jia-cheng) and 983 ms (brianting).

The version stops here by choice. The remaining byte-identical ideas look
like 1–2% each (the output reverse pass only on vectors with active
outputs, skipping zeroing the NEON path does not need, a leaner credit to
gradient rows step). The larger remaining difference is in threading
(about 43 ms of overhead here against ~33 ms in pan-jia-cheng's entry):
both faster entries let each thread sum its own samples, which moves far
less data between cores but makes the order of additions depend on the
thread count or on timing; brianting's validation accuracy changes from
run to run (336–343/360 in the judged runs). This version keeps one fixed
order of additions, so the same input gives the same bits on every run
and every thread count, which matters more for development and research
than the last 20–25%. The speed ranking goes to the entries.

### 15.8 The source split into modules (no change in behavior)

`main.rs` had grown to ~1,900 lines. It now holds only the model's and
task's constants, the mode switches, `check`, `run` and `main`; the rest is
split by what it does: `io.rs` (files), `neuron.rs` (one neuron or synapse
step, the step-by-step eligibility), `groups.rs` (inputs with the same
spike train), `history.rs` (a sample's record, the reverse pass, the
gradient rows), `sample.rs` (one sample's steps forward and backward),
`model.rs` (a batch's gradients, inference), `train.rs` (threads, chunks,
SGD) and `tests.rs`. The items moved unchanged, with `pub(crate)` only
where another module uses them; x86 and aarch64, with and without tests and
the GPU feature, build without warnings.

Checked on the Orin against the build before the split: run, check (both
modes), the portable path and a causal run byte-identical (`d00939d4`,
`83b63dc0` / `d9fc0c1b`, `77134aa3`); the GPU build's run and check too
(`b9bbf9d3`, `1c4a9a4c`); tests pass. Same instruction count (5.0064 G on
1 thread), 1 thread 1142 vs 1138 ms, whole `run.sh` median 242 vs 244 ms
(24 rounds, identical ranges 239–253).
