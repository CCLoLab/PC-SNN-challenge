//! Causal PC-SNN in Rust: the organizer's version for the speed contest.
//!
//!     pcsnn check CHECK.npz CHECK_OUT.txt
//!     pcsnn run INPUTS.npz RESULT.txt
//!
//! (the inputs may also be the plain-text .txt forms). The code is split by
//! what it does: io (files), neuron (one neuron or synapse step), groups
//! (inputs with the same spike train), history (a sample's record, the
//! reverse pass and the gradient rows), sample (one sample's steps forward
//! and backward), model (a batch's gradients, inference), train (threads,
//! chunks and SGD); neon.rs holds the hand-written aarch64 steps and gpu.rs
//! the wgpu version.
//!
//! Same model, formulas and names as causal_pc.py and docs/causal_pc_math.md.
//! Both commands use the same functions, as the rules require. Arrays are
//! flat row-major vectors, so element (k, i) of an n x m array is a[k * m + i].
//! Weights are (pre, post) like the inputs; spikes are 0.0 or 1.0.

// The casts to f32 at the NEON calls do nothing while Real is f32; they keep
// the f64 build compiling.
#![allow(clippy::unnecessary_cast)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::{env, fs, process, thread};

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(target_arch = "aarch64")]
mod neon;

mod groups;
mod history;
mod io;
mod model;
mod neuron;
mod sample;
#[cfg(test)]
mod tests;
mod train;

use groups::*;
use history::*;
use io::*;
use model::*;
use neuron::*;
use sample::*;
use train::*;

const THRESHOLD: Real = 1.0; // every IF neuron fires at voltage >= 1
const STEPS: usize = 32; // time steps per sample
const INPUT_GAIN: Real = 0.5; // input neurons receive 0.5 * pixel per step
const TEACHER_EVERY: usize = 4; // the correct class spikes at t = 3, 7, ..., 31
const FEEDBACK_GAIN: Real = 8.0;
const FEEDBACK_LEAK: Real = 0.25; // feedback also pulls the representation toward the prediction
const FEEDBACK_CLIP: Real = 0.5; // feedback charge is limited to [-0.5, 0.5]
const LEARNING_RATE: Real = 1.0;
const BATCH_SIZE: usize = 64;

/// Floating-point type of the whole computation. float32 puts 4 values in a
/// 128-bit SIMD register (SSE2 on x86, NEON on the Orin) instead of 2; the
/// contest's check tolerances allow it, and accuracy drifts like any change
/// in rounding. Switch to f64 for the double-precision version.
type Real = f32;

/// Error/eligibility low-pass, time constant 2 steps.
fn alpha() -> Real {
    (1.0 - (-0.5f64).exp()) as Real // computed in double, then rounded once
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    process::exit(1)
}

/// buffer resized to len and filled with zeros. Keeps the allocation, so a
/// buffer reused for every batch never goes back to the allocator.
fn zeroed<T: Clone + Default>(buffer: &mut Vec<T>, len: usize) -> &mut [T] {
    buffer.clear();
    buffer.resize(len, T::default());
    buffer
}

fn check(source: &str, output: &str) {
    let case = load(source);

    // Four steps of one IF pair and one eligibility trace, from zero state.
    let (steps, width) = (case["charge"].shape[0], case["charge"].shape[1]);
    let row = |key: &str, t: usize| &case[key].data[t * width..(t + 1) * width];
    let (mut voltage, mut u, mut fired) = (vec![0.0; width], vec![0.0; width], vec![0.0; width]);
    let mut trace = Eligibility::new(1, width, width);
    let (mut spikes, mut voltages, mut eligibilities) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..steps {
        if_step(&mut voltage, row("charge", t), &mut u, &mut fired);
        let slope: Vec<Real> = u.iter().map(|&v| surrogate_slope(v)).collect();
        trace.update(row("pre", t), &slope, row("error", t));
        spikes.extend_from_slice(&fired);
        voltages.extend_from_slice(&voltage);
        eligibilities.extend_from_slice(&trace.trace);
    }

    // One SGD step of the small network on three samples, then free inference.
    let mut model = Model::from(&case);
    let (x, labels) = (&case["small_x"].data, &case["small_y"].data);
    let all: Vec<Real> = (0..labels.len()).map(|k| k as Real).collect();
    let energy = train_batches(&mut model, x, labels, &[&all]);
    let counts = model.spike_counts(x);

    let mut out = String::new();
    save_array(&mut out, "spikes", &[steps, width], &spikes, true);
    save_array(&mut out, "voltage", &[steps, width], &voltages, false);
    save_array(&mut out, "eligibility", &[steps, width + 1, width], &eligibilities, false);
    save_array(&mut out, "gradient_sum", &[width + 1, width], &trace.gradient, false);
    save_array(&mut out, "small_energy", &[], &[energy], false);
    save_array(&mut out, "small_counts", &[labels.len(), model.n_out], &counts, true);
    model.save(&mut out, "updated_");
    fs::write(output, out).unwrap_or_else(|e| fail(&format!("{output}: {e}")));
    if gpu_mode() {
        exit_now();
    }
}

fn run(source: &str, output: &str) {
    let data = load(source);
    let mut model = Model::from(&data);
    let (x_train, y_train, order) = (&data["x_train"].data, &data["y_train"].data, &data["epoch_order"]);
    let count = order.shape[1];
    // 100 epochs of 17 batches, in order.
    let batches: Vec<&[Real]> = order.data.chunks(count).flat_map(|epoch| epoch.chunks(BATCH_SIZE)).collect();
    train_batches(&mut model, x_train, y_train, &batches);
    let x_val = &data["x_val"];
    let mut out = String::new();
    model.save(&mut out, "");
    save_array(&mut out, "predictions", &[x_val.shape[0]], &model.predict(&x_val.data), true);
    fs::write(output, out).unwrap_or_else(|e| fail(&format!("{output}: {e}")));
    if gpu_mode() {
        exit_now();
    }
}

/// End the process at once, without the exit handlers. After a GPU run the
/// driver's handlers tear down the GPU context, which the kernel reclaims
/// anyway: about 70 ms on the Orin. Both commands must end here after
/// training on the GPU: gpu.rs keeps the device, and the handlers can crash
/// on a device still open (seen on the Orin). The output is already written
/// and closed, and nothing is left in a buffer.
fn exit_now() -> ! {
    unsafe extern "C" {
        fn _exit(code: i32) -> !;
    }
    unsafe { _exit(0) }
}

/// Both commands use the reverse-mode eligibility (History::reverse) by
/// default, on the CPU and the GPU; PCSNN_ELIGIBILITY=causal switches them to
/// the causal, step-by-step one.
fn reverse_mode() -> bool {
    match env::var("PCSNN_ELIGIBILITY").as_deref() {
        Ok("reverse") | Err(_) => true,
        Ok("causal") => false,
        Ok(other) => fail(&format!("PCSNN_ELIGIBILITY={other}: use causal or reverse")),
    }
}

/// The hand-written NEON steps (neon.rs) on aarch64 with Real = f32, unless
/// PCSNN_NEON=0. Same results bit for bit; only for comparing speed.
fn neon_mode() -> bool {
    match env::var("PCSNN_NEON").as_deref() {
        Ok("1") | Err(_) => cfg!(target_arch = "aarch64") && size_of::<Real>() == 4,
        Ok("0") => false,
        Ok(other) => fail(&format!("PCSNN_NEON={other}: use 0 or 1")),
    }
}

/// PCSNN_DEVICE=gpu trains on the GPU (gpu.rs), in a build with the gpu
/// feature; cpu, the default, on the CPU threads.
fn gpu_mode() -> bool {
    let gpu = match env::var("PCSNN_DEVICE").as_deref() {
        Ok("gpu") => true,
        Ok("cpu") | Err(_) => false,
        Ok(other) => fail(&format!("PCSNN_DEVICE={other}: use cpu or gpu")),
    };
    if gpu && !cfg!(feature = "gpu") {
        fail("PCSNN_DEVICE=gpu needs a build with the gpu feature: PCSNN_DEVICE=gpu ./build.sh");
    }
    gpu
}

/// PCSNN_THREADS=k trains on k threads instead of THREADS. Only the speed
/// changes, not the results.
fn threads() -> usize {
    match env::var("PCSNN_THREADS") {
        Err(_) => THREADS,
        Ok(k) => k.parse().ok().filter(|&k| k >= 1).unwrap_or_else(|| fail(&format!("PCSNN_THREADS={k}: use a count >= 1"))),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[1..] {
        ["check", source, output] => check(source, output),
        ["run", source, output] => run(source, output),
        _ => fail("usage: pcsnn check|run SOURCE_TXT OUTPUT_TXT"),
    }
}
