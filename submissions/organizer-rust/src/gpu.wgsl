// Training on the GPU: the same steps as Model::loss_and_gradients and
// sgd_step in main.rs, for one batch per pair of dispatches. gpu.rs puts the
// sizes in front of this file: NI, NH, NO, WG (threads per workgroup),
// BATCH_SIZE, ALPHA, REVERSE (the reverse-mode eligibility, as in
// History::reverse; otherwise the causal row_eligibility) and the offsets
// of the parts of `grouping`: SAMPLE_MEMBERS, TRAINS, MEMBERS, GROUP_STARTS
// and GROUP_ROWS; MAX_GROUPS, the most groups of any
// sample; BALLOT and ballot(),
// subgroupBallot's mask of lanes 0-31 when the hidden and output layers fit
// in one subgroup of 32 lanes.
//
// samples: one workgroup per sample. Its whole state (neurons, the input
//     groups, the history of slopes and spikes) lives in workgroup memory;
//     the threads split each step's neurons, then the eligibility rows.
//     Writes the sample's gradient and energy.
//
// Workgroup memory decides how many samples run at once: 8 per SM on the
// Orin Nano needs about 11.5 KB or less per workgroup, so all 64 of a
// batch run in one wave. So the errors are not kept per step: they follow
// from the spikes (error += ALPHA * (target - actual - error)), and
// errors_from_spikes recomputes them where the eligibility needs them.
// update: one thread per parameter adds the batch's gradients in sample
//     order (expanding the group rows) and takes the SGD step, so the next
//     batch sees the new weights.

const THRESHOLD = 1.0;
const STEPS = 32u;
const INPUT_GAIN = 0.5;
const TEACHER_EVERY = 4u;
const FEEDBACK_GAIN = 8.0;
const FEEDBACK_LEAK = 0.25;
const FEEDBACK_CLIP = 0.5;
const LEARNING_RATE = 1.0;

const LANES_PER_COLUMN = WG / NH;  // for the input charges before the steps
const STEPS_PER_LANE = (STEPS + LANES_PER_COLUMN - 1u) / LANES_PER_COLUMN;
const GROUPS_PER_LANE = (MAX_GROUPS + LANES_PER_COLUMN - 1u) / LANES_PER_COLUMN; // layer 0's rows
const LANES_PER_OUTPUT = WG / NO;                                               // layer 1's rows
const ROWS_PER_LANE = (NH + LANES_PER_OUTPUT) / LANES_PER_OUTPUT;               // NH + 1 rows

const P0 = (NI + 1u) * NH;      // layer 0's parameters: weight_0 rows, then bias_0
const P = P0 + (NH + 1u) * NO;  // then layer 1's: weight_1 rows, then bias_1

// A sample's part of `gradients`: its groups' gradient rows (an input's row
// of the weight_0 gradient is its group's), then layer 1's gradient, then
// each input's group within the sample (-1 if it never fires; the bias
// row's last), as f32. update expands the rows.
const LAYER1 = MAX_GROUPS * NH;
const GROUP_OF = LAYER1 + (NH + 1u) * NO;
const STRIDE = GROUP_OF + NI + 1u;
const NONE = 0xffffffffu;       // group of an input that never fires

struct Batch {
    first: u32,  // the batch's rows are order[first..first + n]
    n: u32,
    scale: f32,  // n * STEPS
    energy: u32, // 1 for the last batch, the only one whose energy is read
}

@group(0) @binding(0) var<storage, read_write> params: array<f32>;     // P values, layout above
// Grouping in main.rs, built on the CPU: sample_groups (from 0), sample_members
// (from SAMPLE_MEMBERS), every group's spike train (TRAINS), and every
// member as input | group << 16 (MEMBERS); a sample's bias group comes last
// (its train has every step); then each group's first entry in GROUP_ROWS
// by its index over all samples, plus an end
// (GROUP_STARTS), and the members' weight rows by group (GROUP_ROWS).
@group(0) @binding(1) var<storage, read> grouping: array<u32>;
@group(0) @binding(2) var<storage, read> labels: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;            // rows of every batch, in order
@group(0) @binding(4) var<storage, read_write> gradients: array<f32>;  // BATCH_SIZE x STRIDE, see STRIDE
@group(0) @binding(5) var<storage, read_write> energies: array<f32>;   // per sample; [BATCH_SIZE]: the batch's mean
@group(1) @binding(0) var<uniform> batch: Batch;

fn surrogate_slope(u: f32) -> f32 {
    let d = 1.0 + abs(u - THRESHOLD) / 0.5;
    return 0.5 / (d * d);
}

var<workgroup> group_of: array<u32, NI>;         // the input's group, or NONE
var<workgroup> group_train: array<u32, MAX_GROUPS>; // spike train per group; the bias group last
var<workgroup> group_weight: array<f32, MAX_GROUPS * NH>; // summed weight_0 rows per group, then credits
// weight_1's rows in workgroup memory, with an odd row stride: the
// feedback has hidden lane j read row j, and with stride NO = 10 two lanes
// shared each of 32 memory banks (only 16 used), so each read went twice.
const W1_ROW = NO | 1u;
var<workgroup> weight_1: array<f32, (NH + 1u) * W1_ROW>; // weight_1 rows, then bias_1
var<workgroup> hidden_error: array<f32, NH>;     // published each step for the energy lane
var<workgroup> hidden_spikes: array<f32, NH>;
var<workgroup> hidden_train: array<u32, NH>;      // bit t: the representation neuron spiked at step t
var<workgroup> hidden_predicted: array<u32, NH>;  // bit t: the prediction neuron spiked at step t
var<workgroup> output_train: array<u32, NO>;      // bit t: the output spiked at step t
var<workgroup> output_error: array<f32, NO>;     // published each step for the energy lane
var<workgroup> sent: array<f32, NO>;
var<workgroup> hidden_slope: array<f32, STEPS * NH>;  // STEPS x width: each step's input charge before the steps, which step t replaces with its slope; reverse mode then overwrites the slopes with the influences
var<workgroup> output_slope: array<f32, STEPS * NO>;
var<workgroup> squares: array<f32, STEPS>;       // sum of squared errors per step

// The lane that adds up each step's squared errors during the 32 steps; the
// last one, which no layer here needs. Only the last batch's energy is read
// (train returns it), so only that batch computes it (batch.energy).
const ENERGY_LANE = WG - 1u;

// A neuron's error at every step, as the 32 steps computed it: each step
// moves it ALPHA of the way to desired - actual. In the hidden layer the
// desired is the representation neuron's spike and the actual the
// prediction neuron's; in the output layer, the teacher and the output.
fn errors_from_spikes(actual: u32, desired: u32) -> array<f32, STEPS> {
    var errors: array<f32, STEPS>;
    var error = 0.0;
    for (var t = 0u; t < STEPS; t++) {
        let got = f32(actual >> t & 1u);
        let wanted = f32(desired >> t & 1u);
        error = error + ALPHA * (wanted - got - error);
        errors[t] = error;
    }
    return errors;
}

// The teacher's spike train for output o: every 4th step, on the label only.
fn teacher_train(o: u32, label: u32) -> u32 {
    var bits = 0u;
    if o == label {
        for (var t = TEACHER_EVERY - 1u; t < STEPS; t += TEACHER_EVERY) {
            bits |= 1u << t;
        }
    }
    return bits;
}

@compute @workgroup_size(WG)
fn samples(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let k = group.x;
    let row = order[batch.first + k];
    let label = labels[row];

    // The sample's input groups, from the Grouping, and their weights under
    // this batch's weight_0, as InputGroups::reset sums them.
    // First what does not depend on the sample, so these loads go out
    // while the sample's offsets are still on their way.
    for (var j = lane; j < (NH + 1u) * NO; j += WG) {
        weight_1[j / NO * W1_ROW + j % NO] = params[P0 + j];
    }
    for (var i = lane; i < NI; i += WG) {
        group_of[i] = NONE;
    }
    let first_group = grouping[row];
    let groups = grouping[row + 1u] - first_group;
    let first_member = grouping[SAMPLE_MEMBERS + row];
    let last_member = grouping[SAMPLE_MEMBERS + row + 1u];
    for (var g = lane; g < groups; g += WG) {
        group_train[g] = grouping[TRAINS + first_group + g];
    }
    workgroupBarrier();
    for (var m = first_member + lane; m < last_member; m += WG) {
        let member = grouping[MEMBERS + m];
        if (member & 0xffffu) < NI {
            group_of[member & 0xffffu] = member >> 16u;
        }
    }
    // One lane per group and column: the group's weight rows, from
    // GROUP_ROWS, in input order (row NI is bias_0, for the bias group).
    for (var p = lane; p < groups * NH; p += WG) {
        let group = first_group + p / NH;
        let j = p % NH;
        var sum = 0.0;
        for (var m = grouping[GROUP_STARTS + group]; m < grouping[GROUP_STARTS + group + 1u]; m++) {
            sum += params[grouping[GROUP_ROWS + m] * NH + j];
        }
        group_weight[p] = sum;
    }
    workgroupBarrier();

    // Each step's input charge to each hidden neuron, the sum of the weights
    // of the groups that fire at that step, in group order. It does not
    // depend on the neurons, so it is computed here for all 32 steps, and the
    // steps just read it. Lane (column j, r) takes steps r, r + L, r + 2L...
    // (L lanes per column) and goes through the groups once: each group's
    // weight is loaded once and added to the steps its train has (adding 0
    // to the others changes no sum, which starts at +0 and so is never -0).
    if lane < LANES_PER_COLUMN * NH {
        let j = lane % NH;
        let first = lane / NH;
        var charges: array<f32, STEPS_PER_LANE>;
        for (var g = 0u; g < groups; g++) {
            let weight = group_weight[g * NH + j];
            let train = group_train[g];
            for (var m = 0u; m < STEPS_PER_LANE; m++) {
                let t = min(first + m * LANES_PER_COLUMN, STEPS - 1u);
                charges[m] += select(0.0, weight, (train >> t & 1u) != 0u);
            }
        }
        for (var m = 0u; m < STEPS_PER_LANE; m++) {
            let t = first + m * LANES_PER_COLUMN;
            if t < STEPS {
                hidden_slope[t * NH + j] = charges[m];
            }
        }
    }
    workgroupBarrier();

    // Lane j is hidden neuron j and lane o output o (gpu.rs checks that NH
    // and NO are at most WG): each keeps its neuron's state in registers
    // through the 32 steps, and writes to workgroup memory only what other
    // lanes read. (Keeping lane j's row of weight_1 in registers too was
    // slower, 2.5 ms.)
    var v_pred = 0.0;
    var v_rep = 0.0;
    var hidden_err = 0.0;
    var feedback = 0.0;
    var train = 0u;
    var predicted_train = 0u;
    var v_out = 0.0;
    var out_err = 0.0;
    var out_train = 0u;

    for (var t = 0u; t < STEPS; t++) {
        // Hidden layer: prediction and representation neurons.
        var spiked = false;
        if lane < NH {
            let j = lane;
            let charge = hidden_slope[t * NH + j];
            let u_pred = v_pred + charge;
            let predicted = select(0.0, 1.0, u_pred >= THRESHOLD);
            v_pred = u_pred - THRESHOLD * predicted;
            let u_rep = v_rep + (charge + feedback);
            let spike = select(0.0, 1.0, u_rep >= THRESHOLD);
            v_rep = u_rep - THRESHOLD * spike;
            if !BALLOT {
                hidden_spikes[j] = spike;
            }
            spiked = spike != 0.0;
            train |= u32(spike) << t;
            predicted_train |= u32(predicted) << t;
            hidden_err = hidden_err + ALPHA * (spike - predicted - hidden_err);
            if batch.energy != 0u {
                hidden_error[j] = hidden_err;
            }
            hidden_slope[t * NH + j] = surrogate_slope(u_pred);
        }
        // With BALLOT, bit j: hidden neuron j spiked (lane j). The output
        // lanes are in the same subgroup, so they keep it in a register.
        let fired = ballot(spiked);
        workgroupBarrier();

        // This step's squared errors, hidden part: hidden_error is not
        // written again until the next step's hidden layer.
        var square = 0.0;
        if batch.energy != 0u && lane == ENERGY_LANE {
            for (var j = 0u; j < NH; j++) {
                square += hidden_error[j] * hidden_error[j];
            }
        }

        // Output layer, with the teacher every 4th step.
        if lane < NO {
            let o = lane;
            var charge = 0.0;
            if BALLOT {
                // Only the hidden neurons that spiked, in the same order.
                var bits = fired;
                while bits != 0u {
                    let j = firstTrailingBit(bits);
                    bits &= bits - 1u;
                    charge += weight_1[j * W1_ROW + o];
                }
            } else {
                for (var j = 0u; j < NH; j++) {
                    if hidden_spikes[j] != 0.0 {
                        charge += weight_1[j * W1_ROW + o];
                    }
                }
            }
            charge += weight_1[NH * W1_ROW + o];
            let u = v_out + charge;
            let spike = select(0.0, 1.0, u >= THRESHOLD);
            v_out = u - THRESHOLD * spike;
            out_train |= u32(spike) << t;
            let teaching = t % TEACHER_EVERY == TEACHER_EVERY - 1u && o == label;
            let teacher = select(0.0, 1.0, teaching);
            out_err = out_err + ALPHA * (teacher - spike - out_err);
            if batch.energy != 0u {
                output_error[o] = out_err;
            }
            let slope = surrogate_slope(u);
            output_slope[t * NO + o] = slope;
            sent[o] = out_err * slope;
        }
        workgroupBarrier();

        // The output part: output_error is not written again until the next
        // step's output layer.
        if batch.energy != 0u && lane == ENERGY_LANE {
            for (var o = 0u; o < NO; o++) {
                square += output_error[o] * output_error[o];
            }
            squares[t] = square;
        }

        // Feedback for the next step only, through the current W1^T.
        if lane < NH {
            var message = 0.0;
            for (var o = 0u; o < NO; o++) {
                message += sent[o] * weight_1[lane * W1_ROW + o];
            }
            let f = FEEDBACK_GAIN * message - FEEDBACK_LEAK * hidden_err;
            feedback = clamp(f, -FEEDBACK_CLIP, FEEDBACK_CLIP);
        }
        // The next step's writes to hidden_spikes and sent come after its
        // first barrier, when every lane has finished reading them here.
    }
    // The spike trains, for the eligibility.
    if lane < NH {
        hidden_train[lane] = train;
        hidden_predicted[lane] = predicted_train;
    }
    if lane < NO {
        output_train[lane] = out_train;
    }
    workgroupBarrier();

    let gradient = k * STRIDE; // this sample's part of gradients
    if REVERSE {
        // History::reverse: each column's influence from step 31 down to 0,
        // one lane per column (hidden, then output), written over the slopes:
        //     later(t)     = error(t) + (1 - alpha) * later(t + 1)
        //     influence(t) = alpha * slope(t) * later(t) + (1 - slope(t)) * influence(t + 1)
        if lane < NH + NO {
            var errors: array<f32, STEPS>;
            if lane < NH {
                errors = errors_from_spikes(hidden_predicted[lane], hidden_train[lane]);
            } else {
                errors = errors_from_spikes(output_train[lane - NH], teacher_train(lane - NH, label));
            }
            var later = 0.0;
            var next = 0.0;
            for (var s = 0u; s < STEPS; s++) {
                let t = STEPS - 1u - s;
                if lane < NH {
                    let at = t * NH + lane;
                    let slope = hidden_slope[at];
                    later = fma(1.0 - ALPHA, later, errors[t]);
                    next = fma(ALPHA * slope, later, (1.0 - THRESHOLD * slope) * next);
                    hidden_slope[at] = next;
                } else {
                    let at = t * NO + lane - NH;
                    let slope = output_slope[at];
                    later = fma(1.0 - ALPHA, later, errors[t]);
                    next = fma(ALPHA * slope, later, (1.0 - THRESHOLD * slope) * next);
                    output_slope[at] = next;
                }
            }
        }
        workgroupBarrier();

        // row_influence: a row's sum is its columns' influences at the
        // row's spike times, in step order. A lane takes one column and a
        // few rows, loads each step's influence once and adds it to the rows
        // that spiked then (adding 0 to the others changes no sum, which
        // starts at +0 and so is never -0): independent sums, not one chain
        // of loads per row. Layer 0's credits go over the groups' summed
        // weights, which nothing reads any more.
        if lane < LANES_PER_COLUMN * NH {
            let j = lane % NH;
            let first = lane / NH; // groups first, first + LANES_PER_COLUMN, ...
            var trains: array<u32, GROUPS_PER_LANE>;
            for (var m = 0u; m < GROUPS_PER_LANE; m++) {
                let g = first + m * LANES_PER_COLUMN;
                trains[m] = select(0u, group_train[min(g, MAX_GROUPS - 1u)], g < groups);
            }
            var sums: array<f32, GROUPS_PER_LANE>;
            for (var t = 0u; t < STEPS; t++) {
                let influence = hidden_slope[t * NH + j];
                for (var m = 0u; m < GROUPS_PER_LANE; m++) {
                    sums[m] += select(0.0, influence, (trains[m] >> t & 1u) != 0u);
                }
            }
            for (var m = 0u; m < GROUPS_PER_LANE; m++) {
                let g = first + m * LANES_PER_COLUMN;
                if g < groups {
                    group_weight[g * NH + j] = sums[m];
                }
            }
        }
        if lane < LANES_PER_OUTPUT * NO {
            let o = lane % NO;
            let first = lane / NO; // rows first, first + LANES_PER_OUTPUT, ...; row NH is the bias
            var trains: array<u32, ROWS_PER_LANE>;
            for (var m = 0u; m < ROWS_PER_LANE; m++) {
                let r = first + m * LANES_PER_OUTPUT;
                trains[m] = select(select(0u, 0xffffffffu, r == NH), hidden_train[min(r, NH - 1u)], r < NH);
            }
            var sums: array<f32, ROWS_PER_LANE>;
            for (var t = 0u; t < STEPS; t++) {
                let influence = output_slope[t * NO + o];
                for (var m = 0u; m < ROWS_PER_LANE; m++) {
                    sums[m] -= select(0.0, influence, (trains[m] >> t & 1u) != 0u);
                }
            }
            for (var m = 0u; m < ROWS_PER_LANE; m++) {
                let r = first + m * LANES_PER_OUTPUT;
                if r <= NH {
                    gradients[gradient + LAYER1 + r * NO + o] = sums[m];
                }
            }
        }
    } else {
        // Layer 0: one row per group and column (row_eligibility), the credits
        // written over the groups' summed weights, which nothing reads any more.
        for (var p = lane; p < groups * NH; p += WG) {
            let g = p / NH;
            let j = p % NH;
            let spikes = group_train[g];
            let errors = errors_from_spikes(hidden_predicted[j], hidden_train[j]);
            var voltage = 0.0;
            var trace = 0.0;
            var sum = 0.0;
            for (var t = firstTrailingBit(spikes); t < STEPS; t++) {
                let v = voltage + f32(spikes >> t & 1u);
                let spike = v * hidden_slope[t * NH + j];
                voltage = v - THRESHOLD * spike;
                trace += ALPHA * (spike - trace);
                sum += errors[t] * trace;
            }
            group_weight[p] = sum;
        }

        // Layer 1: one row per hidden neuron plus the bias, all columns.
        for (var p = lane; p < (NH + 1u) * NO; p += WG) {
            let r = p / NO;
            let o = p % NO;
            var spikes = 0xffffffffu;
            if r < NH {
                spikes = hidden_train[r];
            }
            var voltage = 0.0;
            var trace = 0.0;
            var sum = 0.0;
            if spikes != 0u {
                let errors = errors_from_spikes(output_train[o], teacher_train(o, label));
                for (var t = firstTrailingBit(spikes); t < STEPS; t++) {
                    let v = voltage + f32(spikes >> t & 1u);
                    let spike = v * output_slope[t * NO + o];
                    voltage = v - THRESHOLD * spike;
                    trace += ALPHA * (spike - trace);
                    sum -= errors[t] * trace;
                }
            }
            gradients[gradient + LAYER1 + p] = sum;
        }
    }
    workgroupBarrier();

    if batch.energy != 0u && lane == 0u {
        var energy = 0.0;
        for (var t = 0u; t < STEPS; t++) {
            energy += 0.5 * squares[t];
        }
        energies[k] = energy;
    }
    // A group's gradient row is minus its credit; each input's row is its
    // group's (update expands them), the bias row the bias group's.
    for (var p = lane; p < groups * NH; p += WG) {
        gradients[gradient + p] = -group_weight[p];
    }
    for (var i = lane; i <= NI; i += WG) {
        var g = -1.0;
        if i == NI {
            g = f32(groups - 1u);
        } else if group_of[i] != NONE {
            g = f32(group_of[i]);
        }
        gradients[gradient + GROUP_OF + i] = g;
    }
}

// Each thread adds up to 64 values in sample order. Loaded one at a time,
// every load waits for the previous add; loaded LOADS at a time, the loads
// overlap, and the adds still go in the same order (16 was 2.6 ms faster
// than 8, 32 no faster than 16).
const LOADS = 16u;

fn layer1_gradient_sum(q: u32) -> f32 {
    var sum = 0.0;
    var k = 0u;
    for (; k + LOADS <= batch.n; k += LOADS) {
        var v: array<f32, LOADS>;
        for (var i = 0u; i < LOADS; i++) {
            v[i] = gradients[(k + i) * STRIDE + LAYER1 + q];
        }
        for (var i = 0u; i < LOADS; i++) {
            sum += v[i];
        }
    }
    for (; k < batch.n; k++) {
        sum += gradients[k * STRIDE + LAYER1 + q];
    }
    return sum;
}

// Weight_0 row i (or bias_0, i = NI), column j: each sample's value is its
// group's row, or 0 when input i never fires there (adding 0 changes no sum
// here, which starts at +0 and so is never -0). The groups are loaded
// first, then the rows (from row 0 when there is none, then dropped).
fn layer0_gradient_sum(i: u32, j: u32) -> f32 {
    var sum = 0.0;
    var k = 0u;
    for (; k + LOADS <= batch.n; k += LOADS) {
        var g: array<f32, LOADS>;
        for (var m = 0u; m < LOADS; m++) {
            g[m] = gradients[(k + m) * STRIDE + GROUP_OF + i];
        }
        var v: array<f32, LOADS>;
        for (var m = 0u; m < LOADS; m++) {
            let value = gradients[(k + m) * STRIDE + u32(max(g[m], 0.0)) * NH + j];
            v[m] = select(0.0, value, g[m] >= 0.0);
        }
        for (var m = 0u; m < LOADS; m++) {
            sum += v[m];
        }
    }
    for (; k < batch.n; k++) {
        let g = gradients[k * STRIDE + GROUP_OF + i];
        let value = gradients[k * STRIDE + u32(max(g, 0.0)) * NH + j];
        sum += select(0.0, value, g >= 0.0);
    }
    return sum;
}

fn energy_sum() -> f32 {
    var sum = 0.0;
    var k = 0u;
    for (; k + LOADS <= batch.n; k += LOADS) {
        var v: array<f32, LOADS>;
        for (var i = 0u; i < LOADS; i++) {
            v[i] = energies[k + i];
        }
        for (var i = 0u; i < LOADS; i++) {
            sum += v[i];
        }
    }
    for (; k < batch.n; k++) {
        sum += energies[k];
    }
    return sum;
}

// One thread per parameter, and thread P for the batch's mean energy (gpu.rs
// launches at least P + 1).
@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x;
    if p < P0 {
        params[p] -= LEARNING_RATE * (layer0_gradient_sum(p / NH, p % NH) / batch.scale);
    } else if p < P {
        params[p] -= LEARNING_RATE * (layer1_gradient_sum(p - P0) / batch.scale);
    } else if p == P && batch.energy != 0u {
        energies[BATCH_SIZE] = energy_sum() / batch.scale;
    }
}
