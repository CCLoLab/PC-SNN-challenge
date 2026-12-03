//! Input groups: inputs with the same spike train (the same pixel value)
//! share their weight rows' sum and their credit, built once per run.

use crate::*;

/// The inputs of the training samples, grouped. An input neuron's spike
/// train depends only on its pixel value, so the inputs of one sample that
/// share a pixel value fire together, and a zero pixel never fires. Each
/// sample gets one group per distinct pixel value that fires, plus one for
/// the bias, which always fires. A group has a spike train and, under the
/// batch's weights, the sum of its inputs' weight_0 rows (InputGroups), so a
/// step adds one row per firing group instead of one per firing input, and
/// nothing simulates the 64 input neurons.
///
/// This only works because the contest's inputs come from a deterministic,
/// synchronous IF encoder of 17-level pixels. With asynchronous input (event
/// cameras, recorded spikes, Poisson coding) the spike trains differ per
/// input and almost nothing merges; only inputs that never fire can still be
/// skipped.
///
/// Everything here comes from the pixels alone, so it is built once per run:
/// the pixels never change, only the weights do, so the search for distinct
/// pixel values, the spike trains and the per-step firing masks are not
/// redone every batch.
#[derive(Default)]
pub(crate) struct Grouping {
    pub(crate) sample_groups: Vec<usize>,    // sample k owns groups sample_groups[k]..sample_groups[k + 1], bias last
    pub(crate) spikes: Vec<u32>,             // bit t is set when the group fires at step t
    pub(crate) sample_members: Vec<usize>,   // sample k owns members sample_members[k]..sample_members[k + 1]
    pub(crate) members: Vec<(usize, usize)>, // (weight_0 row, group within the sample) for every input that fires, in input order, then the bias (row n_in)
    sample_fire: Vec<usize>,      // sample k owns fire[sample_fire[k]..sample_fire[k + 1]]
    fire: Vec<u64>,               // per step, STEPS x words: bit g of word g / 64 set when group g fires
}

/// The weights of the groups of one chunk's samples under the batch's
/// weight_0 and bias_0.
#[derive(Default)]
pub(crate) struct InputGroups {
    n_out: usize,
    width: usize,              // n_out padded with zero columns to a multiple of HIDDEN_BLOCK
    samples: Vec<usize>,       // the chunk's samples, rows of the Grouping
    sample_groups: Vec<usize>, // chunk sample k owns weight rows sample_groups[k]..sample_groups[k + 1]
    weight: Vec<Real>,         // sum of the group's weight_0 rows, width wide; bias_0 for the bias group
}

/// One sample's groups, as InputGroups::sample returns them.
pub(crate) struct SampleGroups<'g> {
    #[cfg_attr(not(test), allow(dead_code))] // only the test's charge() reads it
    n_out: usize,
    pub(crate) width: usize,
    pub(crate) spikes: &'g [u32],
    pub(crate) weight: &'g [Real],
    pub(crate) members: &'g [(usize, usize)],
    pub(crate) fire: &'g [u64], // STEPS x words, see Grouping
}

impl Grouping {
    /// The groups of each row of x (n x n_in pixels). A group per distinct
    /// pixel value that fires, numbered in order of first appearance, then
    /// the bias group.
    pub(crate) fn new(x: &[Real], n_in: usize) -> Self {
        let mut grouping = Grouping { sample_groups: vec![0], sample_members: vec![0], sample_fire: vec![0], ..Grouping::default() };
        let mut trains: Vec<(Real, u32)> = Vec::new(); // every pixel value seen so far and its spike train
        let mut levels: Vec<(Real, Option<usize>)> = Vec::new(); // this sample's pixel values and their groups
        for pixels in x.chunks_exact(n_in) {
            let first = grouping.spikes.len();
            levels.clear();
            for (i, &pixel) in pixels.iter().enumerate() {
                if pixel == 0.0 {
                    continue; // never fires: the most common pixel, skipped before the search
                }
                let group = match levels.iter().find(|level| level.0 == pixel) {
                    Some(&(_, group)) => group,
                    None => {
                        // A pixel value's spike train never changes, so it is
                        // simulated once per run.
                        let spikes = match trains.iter().find(|known| known.0 == pixel) {
                            Some(&(_, spikes)) => spikes,
                            None => {
                                let spikes = spike_train(pixel);
                                trains.push((pixel, spikes));
                                spikes
                            }
                        };
                        let group = (spikes != 0).then(|| {
                            grouping.spikes.push(spikes);
                            grouping.spikes.len() - 1 - first
                        });
                        levels.push((pixel, group));
                        group
                    }
                };
                if let Some(group) = group {
                    grouping.members.push((i, group));
                }
            }
            grouping.spikes.push(u32::MAX); // the bias input is always 1
            grouping.members.push((n_in, grouping.spikes.len() - 1 - first));
            grouping.sample_groups.push(grouping.spikes.len());
            grouping.sample_members.push(grouping.members.len());
            // Which groups fire at each step, so charge_block visits only
            // those (4.6 of 14.4 per step here) instead of testing every one.
            let groups = &grouping.spikes[first..];
            let words = groups.len().div_ceil(64);
            let base = grouping.fire.len();
            grouping.fire.resize(base + STEPS * words, 0);
            for (g, &spikes) in groups.iter().enumerate() {
                let mut bits = spikes;
                while bits != 0 {
                    let t = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    grouping.fire[base + t * words + g / 64] |= 1 << (g % 64);
                }
            }
            grouping.sample_fire.push(grouping.fire.len());
        }
        grouping
    }
}

impl InputGroups {
    /// The group weights of these samples (rows of the Grouping) under the
    /// current weight_0, bias_0: each group's weight is the sum of its inputs'
    /// weight_0 rows, in input order; the bias group's is bias_0.
    pub(crate) fn reset(&mut self, grouping: &Grouping, samples: &[usize], weight_0: &[Real], bias_0: &[Real]) {
        let n_out = bias_0.len();
        let n_in = weight_0.len() / n_out;
        let width = n_out.div_ceil(HIDDEN_BLOCK) * HIDDEN_BLOCK;
        (self.n_out, self.width) = (n_out, width);
        self.samples.clear();
        self.samples.extend_from_slice(samples);
        self.sample_groups.clear();
        self.sample_groups.push(0);
        self.weight.clear();
        for &k in samples {
            let first = *self.sample_groups.last().unwrap();
            let groups = grouping.sample_groups[k + 1] - grouping.sample_groups[k];
            self.weight.resize((first + groups) * width, 0.0);
            for &(i, group) in &grouping.members[grouping.sample_members[k]..grouping.sample_members[k + 1]] {
                let row = if i == n_in { bias_0 } else { &weight_0[i * n_out..(i + 1) * n_out] };
                let sum = &mut self.weight[(first + group) * width..(first + group) * width + n_out];
                for (sum, w) in sum.iter_mut().zip(row) {
                    *sum += w;
                }
            }
            self.sample_groups.push(first + groups);
        }
    }

    /// Chunk sample k's groups.
    pub(crate) fn sample<'g>(&'g self, grouping: &'g Grouping, k: usize) -> SampleGroups<'g> {
        let row = self.samples[k];
        let (first, last) = (self.sample_groups[k], self.sample_groups[k + 1]);
        SampleGroups {
            n_out: self.n_out,
            width: self.width,
            spikes: &grouping.spikes[grouping.sample_groups[row]..grouping.sample_groups[row + 1]],
            weight: &self.weight[first * self.width..last * self.width],
            members: &grouping.members[grouping.sample_members[row]..grouping.sample_members[row + 1]],
            fire: &grouping.fire[grouping.sample_fire[row]..grouping.sample_fire[row + 1]],
        }
    }
}

impl SampleGroups<'_> {
    /// The hidden charge at step t: the summed rows of the groups that fire.
    /// The bias group comes last, as in weighted_sum.
    /// HIDDEN_BLOCK columns at a time, summed in a fixed-size array that the
    /// compiler keeps in registers instead of loading and storing out for
    /// every group; same additions in the same order.
    #[cfg(test)]
    pub(crate) fn charge(&self, t: usize, out: &mut [Real]) {
        for start in (0..self.n_out).step_by(HIDDEN_BLOCK) {
            let len = HIDDEN_BLOCK.min(self.n_out - start);
            out[start..start + len].copy_from_slice(&self.charge_block(t, start)[..len]);
        }
    }

    /// The bits of the groups that fire at step t.
    #[inline(always)]
    fn fire_at(&self, t: usize) -> &[u64] {
        let words = self.spikes.len().div_ceil(64);
        &self.fire[t * words..(t + 1) * words]
    }

    /// Columns start..start + HIDDEN_BLOCK of the hidden charge at step t,
    /// zero beyond n_out.
    #[inline(always)]
    pub(crate) fn charge_block(&self, t: usize, start: usize) -> [Real; HIDDEN_BLOCK] {
        let mut sum = [0.0; HIDDEN_BLOCK];
        for (word, &fire) in self.fire_at(t).iter().enumerate() {
            let mut bits = fire;
            while bits != 0 {
                let g = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let at = g * self.width + start;
                let weight: &[Real; HIDDEN_BLOCK] = self.weight[at..at + HIDDEN_BLOCK].try_into().unwrap();
                for (s, w) in sum.iter_mut().zip(weight) {
                    *s += w;
                }
            }
        }
        sum
    }
}

/// The spike train of an input neuron with this pixel value, bit t for step
/// t, from the same if_step the free inference uses.
fn spike_train(pixel: Real) -> u32 {
    let (mut voltage, mut u, mut spike) = ([0.0], [0.0], [0.0]);
    let mut train = 0;
    for t in 0..STEPS {
        if_step(&mut voltage, &[INPUT_GAIN * pixel], &mut u, &mut spike);
        if spike[0] != 0.0 {
            train |= 1 << t;
        }
    }
    train
}
