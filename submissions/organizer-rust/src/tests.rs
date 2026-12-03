//! Tests: the optimized paths against the straightforward ones.

use super::*;

fn one_hot(labels: &[Real], n_out: usize) -> Vec<Real> {
    let mut target = vec![0.0; labels.len() * n_out];
    for (k, &label) in labels.iter().enumerate() {
        target[k * n_out + label as usize] = 1.0;
    }
    target
}


/// Allowed difference between two orders of the same additions, relative
/// to the values' scale: about 2e-12 in f64, 1e-3 in f32.
const ROUNDING: Real = 1e4 * Real::EPSILON;

/// Input groups give the same hidden charge as simulating every input
/// neuron, and the grouped layer-0 eligibility gives the full one's
/// gradient, both to rounding, on the first real training batch with
/// made-up slopes and errors.
#[test]
fn input_groups_match_full() {
    let data = load_text(concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/contest/inputs.txt"));
    let (ni, nh) = (data["weight_0"].shape[0], data["weight_0"].shape[1]);
    let (weight_0, bias_0) = (&data["weight_0"].data, &data["bias_0"].data);
    let x: Vec<Real> = data["epoch_order"].data[..BATCH_SIZE].iter()
        .flat_map(|&row| data["x_train"].data[row as usize * ni..(row as usize + 1) * ni].to_vec())
        .collect();
    let n = BATCH_SIZE;
    let wave = |i: usize, t: usize, phase: Real| ((i * 7 + t * 13) as Real * 0.37 + phase).sin();
    let slope = |t: usize| -> Vec<Real> { (0..n * nh).map(|i| 0.3 + 0.2 * wave(i, t, 0.0)).collect() };
    let error = |t: usize| -> Vec<Real> { (0..n * nh).map(|i| 0.5 * wave(i, t, 1.0)).collect() };

    // The whole batch at once, simulating every input neuron.
    let mut full = Eligibility::new(n, ni, nh);
    let charge: Vec<Real> = x.iter().map(|p| INPUT_GAIN * p).collect();
    let (mut voltage, mut u, mut inputs) = (vec![0.0; n * ni], vec![0.0; n * ni], vec![0.0; n * ni]);
    let mut want = Vec::new(); // hidden charge per step, n x nh
    for t in 0..STEPS {
        if_step(&mut voltage, &charge, &mut u, &mut inputs);
        let mut hidden_charge = vec![0.0; n * nh];
        weighted_sum(&inputs, weight_0, bias_0, &mut hidden_charge, ni);
        want.push(hidden_charge);
        full.update(&inputs, &slope(t), &error(t));
    }

    // One sample after another, from the groups, as training does.
    let mut groups = InputGroups::default();
    let samples: Vec<usize> = (0..n).collect();
    let grouping = Grouping::new(&x, ni);
    groups.reset(&grouping, &samples, weight_0, bias_0);
    let mut grouped = InputEligibility::default();
    grouped.reset(ni, nh);
    let mut got = vec![0.0; nh];
    let mut history = History::default();
    for k in 0..n {
        let sample = groups.sample(&grouping, k);
        history.start(nh, HIDDEN_BLOCK, false);
        for t in 0..STEPS {
            sample.charge(t, &mut got);
            let want = &want[t][k * nh..(k + 1) * nh];
            let worst = want.iter().zip(&got).fold(0.0 as Real, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst <= ROUNDING, "sample {k}, step {t}: hidden charge differs by {worst:e}");
            let (s, e) = history.step(t);
            s.copy_from_slice(&slope(t)[k * nh..(k + 1) * nh]);
            e.copy_from_slice(&error(t)[k * nh..(k + 1) * nh]);
        }
        grouped.run(&sample, &history, false, false);
    }
    let scale = full.gradient.iter().fold(0.0 as Real, |m, g| m.max(g.abs()));
    let worst = full.gradient.iter().zip(&grouped.gradient).fold(0.0 as Real, |m, (a, b)| m.max((a - b).abs()));
    assert!(scale > 1.0, "the test batch should give a nonzero gradient");
    assert!(worst <= ROUNDING * scale, "max difference {worst:e} vs gradient scale {scale:e}");
}

/// The .npz inputs give the same arrays, bit for bit, as the text form.
#[test]
fn npz_matches_text() {
    for name in ["inputs", "check"] {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/contest/");
        let (npz, text) = (load_npz(&format!("{dir}{name}.npz")), load_text(&format!("{dir}{name}.txt")));
        for (key, array) in &text {
            let other = &npz[key];
            assert_eq!(array.shape, other.shape, "{name} {key} shape");
            assert!(array.data.iter().zip(&other.data).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} {key} values");
            assert_eq!(array.data.len(), other.data.len(), "{name} {key} length");
        }
    }
}

/// The NEON steps give the portable loops' energy and gradients bit for
/// bit, over the first two epochs' batches (training as it goes, so the
/// network gets past the silent start). Trivially true off aarch64.
#[test]
fn neon_matches_portable() {
    let data = load_text(concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/contest/inputs.txt"));
    let mut model = Model::from(&data);
    let (x, y, order) = (&data["x_train"].data, &data["y_train"].data, &data["epoch_order"].data);
    let grouping = Grouping::new(x, model.n_in);
    let mut portable = Workspace { reverse: true, ..Workspace::default() };
    let mut neon = Workspace { reverse: true, neon: true, ..Workspace::default() };
    for rows in order[..2 * data["epoch_order"].shape[1]].chunks(BATCH_SIZE) {
        let samples: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        let labels: Vec<Real> = samples.iter().map(|&r| y[r]).collect();
        let target = one_hot(&labels, model.n_out);
        let (e_p, g0_p, g1_p) = model.loss_and_gradients(&grouping, &samples, &target, &mut portable, true);
        let (e_n, g0_n, g1_n) = model.loss_and_gradients(&grouping, &samples, &target, &mut neon, true);
        assert_eq!(e_p.to_bits(), e_n.to_bits(), "energy");
        assert!(g0_p.iter().zip(g0_n).all(|(a, b)| a.to_bits() == b.to_bits()), "layer 0 gradient");
        assert!(g1_p.iter().zip(g1_n).all(|(a, b)| a.to_bits() == b.to_bits()), "layer 1 gradient");
        let scale = (samples.len() * STEPS) as Real;
        let (g0, g1) = (g0_p.to_vec(), g1_p.to_vec());
        model.update(&g0, &g1, scale);
    }
}

/// The reverse mode gives the causal mode's gradients to rounding, on the
/// first real training batch.
#[test]
fn reverse_matches_causal() {
    let data = load_text(concat!(env!("CARGO_MANIFEST_DIR"), "/../../artifacts/contest/inputs.txt"));
    let model = Model::from(&data);
    let (ni, no) = (model.n_in, model.n_out);
    let rows = &data["epoch_order"].data[..BATCH_SIZE];
    let x: Vec<Real> = rows.iter()
        .flat_map(|&row| data["x_train"].data[row as usize * ni..(row as usize + 1) * ni].to_vec())
        .collect();
    let labels: Vec<Real> = rows.iter().map(|&row| data["y_train"].data[row as usize]).collect();
    let target = one_hot(&labels, no);
    let mut causal = Workspace::default();
    let mut reverse = Workspace { reverse: true, ..Workspace::default() };
    let (grouping, samples) = (Grouping::new(&x, ni), (0..rows.len()).collect::<Vec<_>>());
    let (energy_c, g0_c, g1_c) = model.loss_and_gradients(&grouping, &samples, &target, &mut causal, true);
    let (energy_r, g0_r, g1_r) = model.loss_and_gradients(&grouping, &samples, &target, &mut reverse, true);
    assert_eq!(energy_c, energy_r, "the forward pass is the same code");
    for (name, a, b) in [("layer 0", g0_c, g0_r), ("layer 1", g1_c, g1_r)] {
        let scale = a.iter().fold(0.0 as Real, |m, g| m.max(g.abs()));
        let worst = a.iter().zip(b).fold(0.0 as Real, |m, (a, b)| m.max((a - b).abs()));
        assert!(scale > 1.0, "{name}: the test batch should give a nonzero gradient");
        assert!(worst <= ROUNDING * scale, "{name}: max difference {worst:e} vs gradient scale {scale:e}");
    }
}
