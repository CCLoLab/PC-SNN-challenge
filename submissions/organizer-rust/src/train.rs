//! Training on threads: batches cut into chunks, the chunk sums added in
//! order, and the SGD step.

use crate::*;

pub(crate) const THREADS: usize = 6; // the Orin has 6 cores

/// The sizes of the chunks a batch is cut into, the units of work threads
/// take in this order; see train(). Large first, single samples last, so the
/// threads run out of work within about one sample of each other (with equal
/// chunks of 4, 16 chunks on 6 threads took 3 rounds where 2.67 would do).
/// Fixed, not derived from the thread count, so results do not depend on it.
const CHUNKS: [usize; 21] = [6, 6, 6, 6, 6, 6, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1];

const _: () = {
    let (mut sum, mut c) = (0, 0);
    while c < CHUNKS.len() {
        sum += CHUNKS[c];
        c += 1;
    }
    assert!(sum == BATCH_SIZE, "CHUNKS must add up to BATCH_SIZE");
};

/// The samples of chunk c, first..last, cut off at the batch's n samples.
fn chunk(c: usize, n: usize) -> (usize, usize) {
    let first: usize = CHUNKS[..c].iter().sum();
    (first.min(n), (first + CHUNKS[c]).min(n))
}

/// What one chunk of a batch sends back: summed energy and gradients.
#[derive(Default)]
struct ChunkResult {
    energy: Real,
    gradient_0: Vec<Real>,
    gradient_1: Vec<Real>,
}

/// The running sum of a batch's chunk results, added in chunk order as
/// each becomes ready, by whichever thread holds the lock.
#[derive(Default)]
struct Reduction {
    next: usize, // the next chunk to add
    sum: ChunkResult,
    energy: Real, // the last finished batch's mean PC energy
}

/// The model, shared by the threads without a lock. train()'s protocol keeps
/// reads and the one writer apart: a chunk reads the weights only between
/// taking the chunk and marking it ready, and the SGD step writes them only
/// after every chunk of the batch is ready and before the next batch opens.
struct SharedModel<'m>(std::cell::UnsafeCell<&'m mut Model>);

unsafe impl Sync for SharedModel<'_> {}

impl<'m> SharedModel<'m> {
    fn get(&self) -> *mut &'m mut Model {
        self.0.get()
    }
}

/// Train on the batches in order: batch b is samples[starts[b]..starts[b +
/// 1]], rows of `grouping`, with these labels.
///
/// Each batch is cut into chunks of CHUNKS samples, which the threads take
/// one at a time, so a thread that drew cheap samples just takes another
/// chunk instead of waiting. Every chunk runs under the batch's weights with
/// its thread's own Workspace, leaves its sums in the slot of its chunk
/// number and marks the slot ready. The slots are added in chunk order by
/// whichever thread holds the reduction lock: each thread tries after every
/// chunk (see `reduce` for why no ready chunk is missed). The thread that adds the last chunk takes the SGD step
/// with lr * gradient / (n * STEPS) and opens the next batch by advancing
/// `open`. No thread is special and nobody waits for one that is still in a
/// chunk to add the others up. Which thread ran or added a chunk never
/// matters, so results depend on CHUNKS but not on the number of threads or
/// on timing.
///
/// The threads live for the whole run. A thread that sees a newer batch
/// open than the one it worked on just moves on; one that gets the lock for
/// a batch that is already done sees `open` has moved and leaves.
/// Returns the last batch's mean PC energy.
fn train(model: &mut Model, grouping: &Grouping, samples: &[usize], starts: &[usize], labels: &[Real],
         threads: usize, reverse: bool) -> Real {
    let (no, batches, slots) = (model.n_out, starts.len() - 1, CHUNKS.len());
    let results: Vec<Mutex<ChunkResult>> = (0..slots).map(|_| Mutex::default()).collect();
    let ready: Vec<AtomicBool> = (0..slots).map(|_| AtomicBool::new(false)).collect();
    let open = AtomicUsize::new(0); // the batch being trained; batches when done
    let take = AtomicU64::new(0); // batch << 32 | the next chunk to take
    let reduction = Mutex::new(Reduction::default());
    let model = SharedModel(std::cell::UnsafeCell::new(model));
    let neon = neon_mode();
    let size = |b: usize| starts[b + 1] - starts[b];
    let chunks = |n: usize| (0..slots).take_while(|&c| chunk(c, n).0 < n).count();

    let reduced = AtomicUsize::new(0); // Reduction::next, readable without the lock

    // Add the ready chunks of batch b in order, if the lock is free; after
    // the last one, the SGD step and the next batch. Called right after
    // marking a chunk ready, behind a SeqCst fence. If the lock is taken,
    // its holder sees that chunk: it checks again after unlocking, behind
    // its own fence, and one of the two fences' threads sees the other's
    // write. So a ready chunk is never left behind, and threads with no
    // chunk left just watch `open` instead of competing for the lock.
    let reduce = |b: usize| loop {
        let Ok(mut reduction) = reduction.try_lock() else { return };
        if open.load(Ordering::Acquire) != b {
            return; // done already
        }
        let n = size(b);
        let count = chunks(n);
        let Reduction { next, sum, energy } = &mut *reduction;
        while *next < count && ready[*next].load(Ordering::Acquire) {
            ready[*next].store(false, Ordering::Relaxed); // for the next batch, which opens below
            let chunk = results[*next].lock().unwrap();
            if *next == 0 {
                sum.energy = chunk.energy;
                sum.gradient_0.clone_from(&chunk.gradient_0);
                sum.gradient_1.clone_from(&chunk.gradient_1);
            } else {
                sum.energy += chunk.energy;
                for (s, g) in sum.gradient_0.iter_mut().zip(&chunk.gradient_0) {
                    *s += g;
                }
                for (s, g) in sum.gradient_1.iter_mut().zip(&chunk.gradient_1) {
                    *s += g;
                }
            }
            *next += 1;
        }
        reduced.store(*next, Ordering::Relaxed);
        if *next == count {
            let scale = (n * STEPS) as Real;
            // Safety: every chunk of batch b is ready, so no thread reads the
            // model until `open` moves on below.
            let model = unsafe { &mut **model.get() };
            model.update(&sum.gradient_0, &sum.gradient_1, scale);
            *energy = sum.energy / scale;
            *next = 0;
            reduced.store(0, Ordering::Relaxed);
            take.store(((b + 1) as u64) << 32, Ordering::Relaxed);
            open.store(b + 1, Ordering::Release);
            return;
        }
        drop(reduction);
        std::sync::atomic::fence(Ordering::SeqCst);
        let next = reduced.load(Ordering::Relaxed);
        if open.load(Ordering::Acquire) != b || next >= count || !ready[next].load(Ordering::Acquire) {
            return;
        }
    };

    // One thread: every batch it sees open, until the last.
    let worker = || {
        let mut workspace = Workspace { reverse, neon, ..Workspace::default() };
        let mut target: Vec<Real> = Vec::new();
        let mut seen = 0; // the next batch this thread has not worked on
        loop {
            spin_until(|| open.load(Ordering::Acquire) >= seen);
            let b = open.load(Ordering::Acquire);
            if b >= batches {
                return;
            }
            let n = size(b);
            let count = chunks(n) as u64;
            let rows = &samples[starts[b]..starts[b + 1]];
            loop {
                // Take chunk c of batch b, unless the batch moved on or ran out.
                let mut v = take.load(Ordering::Relaxed);
                let c = loop {
                    if v >> 32 != b as u64 || v & 0xffff_ffff >= count {
                        break None;
                    }
                    match take.compare_exchange_weak(v, v + 1, Ordering::Acquire, Ordering::Relaxed) {
                        Ok(_) => break Some((v & 0xffff_ffff) as usize),
                        Err(now) => v = now,
                    }
                };
                let Some(c) = c else { break };
                let (first, last) = chunk(c, n);
                let rows = &rows[first..last];
                target.clear();
                for &row in rows {
                    target.extend((0..no).map(|o| if o == labels[row] as usize { 1.0 } else { 0.0 }));
                }
                {
                    // Safety: batch b is open and chunk c is not ready, so the
                    // SGD step cannot run while this reference lives.
                    let model: &Model = unsafe { &**model.get() };
                    // Only the last batch's energy is reported (and only
                    // by check); the others are not computed.
                    let (energy, _, _) = model.loss_and_gradients(grouping, rows, &target, &mut workspace, b + 1 == batches);
                    // Swap the gradients into the slot instead of copying them:
                    // the workspace zeroes its buffers at the next chunk anyway.
                    let result = &mut *results[c].lock().unwrap();
                    result.energy = energy;
                    std::mem::swap(&mut result.gradient_0, &mut workspace.input_eligibility.gradient);
                    std::mem::swap(&mut result.gradient_1, &mut workspace.hidden_gradient);
                }
                ready[c].store(true, Ordering::Release);
                std::sync::atomic::fence(Ordering::SeqCst);
                reduce(b);
            }
            // No chunk left: the threads still in chunks add them up.
            spin_until(|| open.load(Ordering::Acquire) != b);
            seen = b + 1;
        }
    };

    thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(worker);
        }
        worker();
    });
    let energy = reduction.lock().unwrap().energy;
    energy
}

/// Spin until done() holds; after a while, yield between checks.
fn spin_until(done: impl Fn() -> bool) {
    let mut spins = 0u32;
    while !done() {
        spins += 1;
        if spins < 1 << 16 {
            std::hint::spin_loop();
        } else {
            thread::yield_now();
        }
    }
}

/// SGD on one layer; the gradient's last row belongs to the bias.
pub(crate) fn sgd_step(weight: &mut [Real], bias: &mut [Real], gradient: &[Real], scale: Real) {
    let (rows, last) = gradient.split_at(weight.len());
    for (w, g) in weight.iter_mut().zip(rows) {
        *w -= LEARNING_RATE * (g / scale);
    }
    for (b, g) in bias.iter_mut().zip(last) {
        *b -= LEARNING_RATE * (g / scale);
    }
}

/// Train on the batches in order, batch b being the samples rows[b] of x
/// with these labels: on the CPU threads, or on the GPU with
/// PCSNN_DEVICE=gpu. Returns the last batch's mean PC energy.
pub(crate) fn train_batches(model: &mut Model, x: &[Real], labels: &[Real], rows: &[&[Real]]) -> Real {
    if gpu_mode() {
        #[cfg(feature = "gpu")]
        return gpu::train(model, x, labels, rows, reverse_mode());
    }
    let grouping = Grouping::new(x, model.n_in);
    let samples: Vec<usize> = rows.iter().flat_map(|rows| rows.iter().map(|&row| row as usize)).collect();
    let mut starts = vec![0];
    for rows in rows {
        assert!(rows.len() <= BATCH_SIZE, "a batch has at most BATCH_SIZE samples");
        starts.push(starts.last().unwrap() + rows.len());
    }
    train(model, &grouping, &samples, &starts, labels, threads(), reverse_mode())
}
