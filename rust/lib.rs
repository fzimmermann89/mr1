//! Prepass and plan layout of the phase distribution graph (PDG) engine.
//!
//! One exported function, `build_graph`: it simulates one representative voxel per tissue on the
//! nominal sequence, estimates how much signal every configuration state can still produce,
//! selects the states worth simulating and returns them as flat index arrays.
//!
//! A state is `(kind, k, τ)`: transverse (`F`, a Fourier component of `Mxy`) or longitudinal
//! (`Z`, with `Mz = 2 Re(Z e^{-iφ})`, so the relaxed state is `Z(0, 0) = 1/2`). Layer `r + 1`
//! holds the states after pulse `r`; layer 0 holds only the initial `Z(0, 0)`.

use std::collections::HashMap;
use std::f64::consts::PI;

use numpy::{Complex64, IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Grid step of the state keys, relative to the largest k (time) reached within a repetition.
const GRID_RESOLUTION: f64 = 1.0 / 1_048_576.0;
/// States closer than this fraction of a grid step to a cell edge also match the neighbouring cell.
const MERGE_TOLERANCE: f64 = 0.25;
/// Smoothed cutoff of `'sinc'` voxels, as in `mr1.pdg.data`.
const SINC_EDGE_OFFSET: f64 = 0.5;
const SINC_EDGE_STEEPNESS: f64 = 100.0;

/// RF relations, named target-source: `-` targets read the complex conjugate of their source.
const PP: u8 = 0; // F(k, τ) -> F(k, τ)
const PZ: u8 = 1; // Z(k, τ) -> F(k, τ)
const ZP: u8 = 2; // F(k, τ) -> Z(k, τ)
const ZZ: u8 = 3; // Z(k, τ) -> Z(k, τ)
const MP: u8 = 4; // F(k, τ)* -> F(-k, -τ)
const MZ: u8 = 5; // Z(k, τ)* -> F(-k, -τ)

type Key = (bool, [i64; 4]);

/// A state of the merged graph, with the largest estimates of all tissues.
struct Node {
    transverse: bool,
    /// (kz, ky, kx) [cycles/m] and τ [s] at the start of the repetition.
    kt: [f64; 4],
    /// Incoming RF edges: (index in the previous layer, relation).
    sources: Vec<(usize, u8)>,
    emitted: f64,
    latent: f64,
}

#[derive(Default)]
struct Layer {
    nodes: Vec<Node>,
    index: HashMap<Key, usize>,
}

impl Layer {
    /// Index of the state at `kt`, created if no state lies within the merge tolerance.
    fn find_or_insert(&mut self, transverse: bool, kt: [f64; 4], unit: &[f64; 4]) -> usize {
        let scaled: [f64; 4] = std::array::from_fn(|a| kt[a] / unit[a]);
        let cell: [i64; 4] = std::array::from_fn(|a| scaled[a].round() as i64);
        // Step to the neighbouring cell along every axis on which the state is close to the cell edge.
        let step: [i64; 4] = std::array::from_fn(|a| {
            let offset = scaled[a] - cell[a] as f64;
            if offset.abs() > 0.5 - MERGE_TOLERANCE {
                if offset > 0.0 {
                    1
                } else {
                    -1
                }
            } else {
                0
            }
        });
        // The own cell first, then every combination of steps (bit `a` of `choice`: step along axis `a`).
        for choice in 0..16usize {
            let steps: [i64; 4] = std::array::from_fn(|a| (choice >> a & 1) as i64);
            if (0..4).any(|a| steps[a] == 1 && step[a] == 0) {
                continue;
            }
            let neighbour: [i64; 4] = std::array::from_fn(|a| cell[a] + steps[a] * step[a]);
            if let Some(&found) = self.index.get(&(transverse, neighbour)) {
                return found;
            }
        }
        let new = self.nodes.len();
        self.nodes.push(Node { transverse, kt, sources: Vec::new(), emitted: 0.0, latent: 0.0 });
        self.index.insert((transverse, cell), new);
        new
    }
}

/// Nominal trajectory of one repetition, relative to its start.
struct Repetition {
    /// Moment (kz, ky, kx) and time at the end of every event.
    moment: Vec<[f64; 4]>,
    /// ∫ k dt up to the end of every event.
    first: Vec<[f64; 3]>,
    /// ∫ |k|² dt up to the end of every event.
    second: Vec<f64>,
    /// Events that end with an ADC sample.
    adc: Vec<usize>,
}

impl Repetition {
    fn new(event_time: &[f64], gradm: &[[f64; 3]], adc: &[bool]) -> Self {
        let (mut k, mut t, mut first, mut second) = ([0.0; 3], 0.0, [0.0; 3], 0.0);
        let mut rep = Repetition { moment: vec![], first: vec![], second: vec![], adc: vec![] };
        for e in 0..event_time.len() {
            let (dt, before) = (event_time[e], k);
            for a in 0..3 {
                k[a] += gradm[e][a];
                first[a] += dt * (before[a] + k[a]) / 2.0;
                second += dt * (before[a] * before[a] + before[a] * k[a] + k[a] * k[a]) / 3.0;
            }
            t += dt;
            rep.moment.push([k[0], k[1], k[2], t]);
            rep.first.push(first);
            rep.second.push(second);
            if adc[e] {
                rep.adc.push(e);
            }
        }
        rep
    }

    fn total(&self) -> [f64; 4] {
        *self.moment.last().unwrap()
    }

    /// Diffusion weighting `(2π)² ∫ |k0 + k(t)|² dt` up to the end of event `e` [s/m²].
    fn b_value(&self, k0: &[f64; 4], e: usize) -> f64 {
        let cross: f64 = (0..3).map(|a| k0[a] * self.first[e][a]).sum();
        let square: f64 = (0..3).map(|a| k0[a] * k0[a]).sum();
        4.0 * PI * PI * (square * self.moment[e][3] + 2.0 * cross + self.second[e])
    }
}

#[derive(Clone, Copy)]
enum VoxelShape {
    Sinc,
    Box,
    Point,
}

/// Attenuation of a voxel's signal at k-space position `k`, see `mr1.pdg.data.Voxels.dephasing`.
fn dephasing(k: &[f64; 3], nyquist: &[f64; 3], voxel_shape: VoxelShape) -> f64 {
    match voxel_shape {
        VoxelShape::Sinc => (0..3)
            .map(|a| 1.0 / (1.0 + (-(nyquist[a] - k[a].abs() + SINC_EDGE_OFFSET) * SINC_EDGE_STEEPNESS).exp()))
            .product(),
        VoxelShape::Box => (0..3)
            .map(|a| {
                let x = PI * k[a] / (2.0 * nyquist[a]);
                if x == 0.0 {
                    1.0
                } else {
                    (x.sin() / x).abs()
                }
            })
            .product(),
        VoxelShape::Point => 1.0,
    }
}

/// Mixing weights of the six RF relations for every pulse, at the relative B1 magnitude `b1`:
/// a rotation with `a = cos(θ/2)`, `b = -i e^{iφ} sin(θ/2)` and `θ = b1 · angle`.
fn pulse_weights(angle: &[f64], phase: &[f64], b1: f64) -> Vec<[Complex64; 6]> {
    (0..angle.len())
        .map(|r| {
            let theta = b1 * angle[r];
            let rotate = Complex64::from_polar(1.0, phase[r]);
            let excite = Complex64::new(0.0, -theta.sin()) * rotate;
            let store = Complex64::new(0.0, -theta.sin() / 2.0) * rotate.conj();
            let flip = rotate * rotate * (theta / 2.0).sin().powi(2);
            [(theta / 2.0).cos().powi(2).into(), excite, store, theta.cos().into(), flip, excite]
        })
        .collect()
}

/// What all runs of the prepass share.
struct Prepass {
    reps: Vec<Repetition>,
    /// Grid steps of the state keys: one for the three k axes and one for τ.
    unit: [f64; 4],
    nyquist: [f64; 3],
    voxel_shape: VoxelShape,
    /// A run follows at most this many states per repetition, the strongest ones.
    max_state_count: usize,
    /// A run drops states with less magnetization.
    min_state_mag: f64,
}

/// Simulate one tissue `(T1, T2, T2', D)` on the shared graph: add the states it reaches and raise
/// their estimates of the emitted and the latent signal.
fn simulate_tissue(prepass: &Prepass, layers: &mut [Layer], weights: &[[Complex64; 6]], tissue: [f64; 4]) {
    let Prepass { reps, unit, nyquist, voxel_shape, max_state_count, min_state_mag } = prepass;
    let [r1, r2, r2dash, diffusion] = [1.0 / tissue[0], 1.0 / tissue[1], 1.0 / tissue[2], tissue[3]];
    // Per layer and node of this tissue: reached, |value| after the pulse, signal per unit value,
    // relaxation factor over the repetition, value at the next pulse.
    let mut alive: Vec<Vec<bool>> = vec![vec![true]];
    let mut magnitude: Vec<Vec<f64>> = vec![vec![0.5]];
    let mut gain: Vec<Vec<f64>> = vec![vec![0.0]];
    let mut decay: Vec<Vec<f64>> = vec![vec![1.0]];
    let mut relaxed: Vec<Complex64> = vec![Complex64::new(0.5, 0.0)];

    for (r, rep) in reps.iter().enumerate() {
        let (before, after) = layers.split_at_mut(r + 1);
        let (previous, layer) = (&before[r], &mut after[0]);
        let moved = if r > 0 { reps[r - 1].total() } else { [0.0; 4] };
        let mut mixed: Vec<Complex64> = vec![Complex64::new(0.0, 0.0); layer.nodes.len()];
        let mut reached: Vec<bool> = vec![false; layer.nodes.len()];
        // Longitudinal sources first: a state inherits its trajectory from its first source (see `parent`).
        let mut order: Vec<usize> = (0..previous.nodes.len()).filter(|&i| alive[r][i]).collect();
        order.sort_by_key(|&i| previous.nodes[i].transverse);
        for source in order {
            let (node, value) = (&previous.nodes[source], relaxed[source]);
            let children = if node.transverse {
                let at: [f64; 4] = std::array::from_fn(|a| node.kt[a] + moved[a]);
                [(false, at, ZP, value), (true, at, PP, value), (true, at.map(|x| -x), MP, value.conj())]
            } else {
                let at = node.kt;
                [(false, at, ZZ, value), (true, at, PZ, value), (true, at.map(|x| -x), MZ, value.conj())]
            };
            for (transverse, kt, relation, read) in children {
                let target = layer.find_or_insert(transverse, kt, unit);
                if target >= mixed.len() {
                    mixed.resize(target + 1, Complex64::new(0.0, 0.0));
                    reached.resize(target + 1, false);
                }
                mixed[target] += weights[r][relation as usize] * read;
                reached[target] = true;
                if !layer.nodes[target].sources.contains(&(source, relation)) {
                    layer.nodes[target].sources.push((source, relation));
                }
            }
        }

        // Keep the strongest states; Z(0, 0) always stays.
        let strength: Vec<f64> =
            (0..mixed.len()).map(|i| mixed[i].norm() * if layer.nodes[i].transverse { 1.0 } else { 2.0 }).collect();
        let mut order: Vec<usize> = (1..mixed.len()).filter(|&i| reached[i]).collect();
        order.sort_by(|&a, &b| strength[b].total_cmp(&strength[a]));
        let mut kept = vec![false; mixed.len()];
        kept[0] = true;
        for &i in order.iter().take(max_state_count.saturating_sub(1)) {
            kept[i] = strength[i] >= *min_state_mag;
        }

        let duration = rep.total()[3];
        let last = rep.moment.len() - 1;
        let mut layer_gain = vec![0.0; mixed.len()];
        let mut layer_decay = vec![0.0; mixed.len()];
        relaxed = vec![Complex64::new(0.0, 0.0); mixed.len()];
        for i in (0..mixed.len()).filter(|&i| kept[i]) {
            let node = &mut layer.nodes[i];
            if node.transverse {
                for &e in &rep.adc {
                    let at: [f64; 4] = std::array::from_fn(|a| node.kt[a] + rep.moment[e][a]);
                    let t = rep.moment[e][3];
                    let exponent = at[3].abs() * r2dash + t * r2 + diffusion * rep.b_value(&node.kt, e);
                    layer_gain[i] += dephasing(&[at[0], at[1], at[2]], nyquist, *voxel_shape) * (-exponent).exp();
                }
                layer_decay[i] = (-duration * r2 - diffusion * rep.b_value(&node.kt, last)).exp();
                relaxed[i] = mixed[i] * layer_decay[i];
            } else {
                let square: f64 = (0..3).map(|a| node.kt[a] * node.kt[a]).sum();
                layer_decay[i] = (-duration * r1 - diffusion * 4.0 * PI * PI * square * duration).exp();
                relaxed[i] = mixed[i] * layer_decay[i];
                if i == 0 {
                    relaxed[i] += -(-duration * r1).exp_m1() / 2.0;
                }
            }
            node.emitted = node.emitted.max(mixed[i].norm() * layer_gain[i]);
        }
        alive.push(kept);
        magnitude.push(mixed.iter().map(|v| v.norm()).collect());
        gain.push(layer_gain);
        decay.push(layer_decay);
    }

    // Latent signal: the largest signal a state or any of its descendants emits.
    for l in (1..layers.len()).rev() {
        let (below, above) = gain.split_at_mut(l);
        for (i, node) in layers[l].nodes.iter().enumerate().take(alive[l].len()) {
            if alive[l][i] {
                for &(source, relation) in &node.sources {
                    if alive[l - 1][source] {
                        let through = decay[l - 1][source] * weights[l - 1][relation as usize].norm() * above[0][i];
                        below[l - 1][source] = below[l - 1][source].max(through);
                    }
                }
            }
        }
        for (i, node) in layers[l].nodes.iter_mut().enumerate().take(alive[l].len()) {
            if alive[l][i] {
                node.latent = node.latent.max(magnitude[l][i] * above[0][i]);
            }
        }
    }
}

/// Whether `value` passes a threshold relative to `largest`; a zero threshold keeps everything.
fn passes(value: f64, threshold: f64, largest: f64) -> bool {
    threshold == 0.0 || (value > 0.0 && value >= threshold * largest)
}

/// Which states are simulated and read out, and from which source each takes its trajectory.
struct Selection {
    /// Per layer and node: the state is simulated.
    kept: Vec<Vec<bool>>,
    /// Per layer and node: the state is read out.
    measured: Vec<Vec<bool>>,
    /// Per layer and node: (index in the previous layer, relation) of the parent.
    parent: Vec<Vec<(usize, u8)>>,
}

/// Select the states to read out by their emitted signal and the states to simulate by their latent signal.
///
/// The parent of a state, from which the main pass derives its trajectory, is its first kept
/// source; if none is kept, its first source, which is then kept as well.
fn select(layers: &[Layer], reps: &[Repetition], min_emitted_signal: f64, min_latent_signal: f64) -> Selection {
    let all = || layers.iter().flat_map(|layer| layer.nodes.iter());
    let largest_latent = all().map(|n| n.latent).fold(0.0, f64::max);
    let largest_emitted = all().map(|n| n.emitted).fold(0.0, f64::max);
    let mut measured: Vec<Vec<bool>> = Vec::new();
    let mut kept: Vec<Vec<bool>> = Vec::new();
    for (l, layer) in layers.iter().enumerate() {
        let samples = l > 0 && !reps[l - 1].adc.is_empty();
        let read: Vec<bool> = layer
            .nodes
            .iter()
            .map(|n| n.transverse && samples && passes(n.emitted, min_emitted_signal, largest_emitted))
            .collect();
        kept.push(
            (0..layer.nodes.len())
                .map(|i| i == 0 || read[i] || passes(layer.nodes[i].latent, min_latent_signal, largest_latent))
                .collect(),
        );
        measured.push(read);
    }
    let mut parent: Vec<Vec<(usize, u8)>> = layers.iter().map(|layer| vec![(0, ZZ); layer.nodes.len()]).collect();
    for l in (1..layers.len()).rev() {
        let (below, above) = kept.split_at_mut(l);
        for (i, node) in layers[l].nodes.iter().enumerate() {
            if above[0][i] {
                let first_kept = node.sources.iter().find(|&&(source, _)| below[l - 1][source]);
                let chosen = *first_kept.unwrap_or(&node.sources[0]);
                below[l - 1][chosen.0] = true;
                parent[l][i] = chosen;
            }
        }
    }
    Selection { kept, measured, parent }
}

/// Run the prepass for all tissues, select the states to simulate and return the plan layout.
///
/// Every tissue, a row `(T1, T2, T2', D)` of `tissues`, is simulated once per relative B1 magnitude
/// in `b1` and per set of pulses, a row of `angle` [rad] and `phase` [rad] (e.g. the pulses as the
/// pools of different chemical shift see them); the estimates of a state are the largest of all runs.
/// `angle` must not be negative.
///
/// States merge on the grid `kt_grid`, steps of (kz, ky, kx) [cycles/m] and τ [s]; an infinite step
/// merges all states along that axis. Without it, the grid is a small fraction of the largest k and
/// time reached within a repetition.
///
/// Returns a dict of arrays. States are numbered layer by layer, inside a layer as
/// `[Z(0, 0), other Z, measured F, other F]`:
/// - per layer: `layer_sizes`, `measured_counts`;
/// - per state: `parent`, `mirrored`, `transverse`, `emitted`, `latent`, and `kt`, its nominal
///   (kz, ky, kx, τ) at the start of its repetition;
/// - per RF edge, sorted by target: `edge_source`, `edge_target`, `edge_relation`.
#[pyfunction]
#[pyo3(signature = (angle, phase, b1, event_counts, event_time, gradm, adc, tissues, min_emitted_signal,
    min_latent_signal, max_state_count, min_state_mag, nyquist, voxel_shape, kt_grid=None))]
#[allow(clippy::too_many_arguments)]
fn build_graph<'py>(
    py: Python<'py>,
    angle: PyReadonlyArray2<'py, f64>,
    phase: PyReadonlyArray2<'py, f64>,
    b1: Vec<f64>,
    event_counts: Vec<usize>,
    event_time: PyReadonlyArray1<'py, f64>,
    gradm: PyReadonlyArray2<'py, f64>,
    adc: PyReadonlyArray1<'py, bool>,
    tissues: PyReadonlyArray2<'py, f64>,
    min_emitted_signal: f64,
    min_latent_signal: f64,
    max_state_count: Option<usize>,
    min_state_mag: f64,
    nyquist: [f64; 3],
    voxel_shape: &str,
    kt_grid: Option<[f64; 4]>,
) -> PyResult<Bound<'py, PyDict>> {
    let (angle, phase) = (angle.as_array(), phase.as_array());
    let (event_time, gradm, adc) = (event_time.as_array(), gradm.as_array(), adc.as_array());
    let tissues = tissues.as_array();
    let events: usize = event_counts.iter().sum();
    let invalid = |message: &str| Err(PyValueError::new_err(message.to_string()));
    if angle.nrows() == 0 || angle.ncols() != event_counts.len() || phase.dim() != angle.dim() {
        return invalid("angle and phase need shape (pulse sets, repetitions)");
    }
    if kt_grid.is_some_and(|grid| grid.iter().any(|&step| step.is_nan() || step <= 0.0)) {
        return invalid("the steps of kt_grid must be positive");
    }
    if angle.iter().any(|&x| x.is_nan() || x < 0.0) {
        return invalid("angle must not be negative: use the opposite phase");
    }
    if event_counts.is_empty() || event_counts.contains(&0) {
        return invalid("event_counts must be nonempty, with at least one event per repetition");
    }
    if event_time.len() != events || gradm.dim() != (events, 3) || adc.len() != events {
        return invalid("event_time, gradm and adc need one row per event");
    }
    if b1.is_empty() || tissues.nrows() == 0 || tissues.ncols() != 4 {
        return invalid("the prepass needs at least one B1 value and one tissue (T1, T2, T2', D)");
    }
    if tissues.rows().into_iter().any(|t| !(t[0] > 0.0 && t[1] > 0.0 && t[2] > 0.0 && t[3] >= 0.0)) {
        return invalid("tissues need T1, T2, T2' > 0 and D >= 0");
    }
    let voxel_shape = match voxel_shape {
        "sinc" => VoxelShape::Sinc,
        "box" => VoxelShape::Box,
        "point" => VoxelShape::Point,
        _ => return invalid(&format!("Unknown voxel shape '{voxel_shape}'")),
    };

    let mut reps = Vec::with_capacity(event_counts.len());
    let mut start = 0;
    for &count in &event_counts {
        let range = start..start + count;
        let time: Vec<f64> = range.clone().map(|e| event_time[e]).collect();
        let moment: Vec<[f64; 3]> = range.clone().map(|e| [gradm[[e, 0]], gradm[[e, 1]], gradm[[e, 2]]]).collect();
        let sampled: Vec<bool> = range.map(|e| adc[e]).collect();
        reps.push(Repetition::new(&time, &moment, &sampled));
        start += count;
    }
    // One grid step for k (relative to the largest excursion in a repetition) and one for τ.
    let extent = |a: usize| reps.iter().flat_map(|rep| rep.moment.iter()).map(|m| m[a].abs()).fold(0.0, f64::max);
    let k_unit = (extent(0).max(extent(1)).max(extent(2)) * GRID_RESOLUTION).max(f64::MIN_POSITIVE);
    let unit = kt_grid.unwrap_or([k_unit, k_unit, k_unit, (extent(3) * GRID_RESOLUTION).max(f64::MIN_POSITIVE)]);
    let max_state_count = max_state_count.unwrap_or(usize::MAX);
    let prepass = Prepass { reps, unit, nyquist, voxel_shape, max_state_count, min_state_mag };

    // The order of the runs matters: the first run that reaches a state fixes its position and its sources.
    let mut layers: Vec<Layer> = (0..=prepass.reps.len()).map(|_| Layer::default()).collect();
    for layer in layers.iter_mut() {
        layer.find_or_insert(false, [0.0; 4], &unit); // Z(0, 0) is node 0 of every layer
    }
    let mut weights: Vec<Vec<[Complex64; 6]>> = Vec::new();
    for (angle, phase) in angle.rows().into_iter().zip(phase.rows()) {
        let (angle, phase) = (angle.to_vec(), phase.to_vec());
        weights.extend(b1.iter().map(|&scale| pulse_weights(&angle, &phase, scale)));
    }
    for tissue in tissues.rows() {
        for weights in &weights {
            simulate_tissue(&prepass, &mut layers, weights, [tissue[0], tissue[1], tissue[2], tissue[3]]);
        }
    }
    let Selection { kept, measured, parent } = select(&layers, &prepass.reps, min_emitted_signal, min_latent_signal);

    // Numbering: layer by layer, [Z(0, 0), other Z, measured F, other F].
    let mut number: Vec<Vec<usize>> = layers.iter().map(|layer| vec![usize::MAX; layer.nodes.len()]).collect();
    let (mut layer_sizes, mut measured_counts) = (Vec::new(), Vec::new());
    let (mut out_emitted, mut out_latent, mut out_kt) = (Vec::new(), Vec::new(), Vec::new());
    let (mut out_parent, mut out_mirrored, mut out_transverse) = (Vec::new(), Vec::new(), Vec::new());
    let (mut edge_source, mut edge_target, mut edge_relation) = (Vec::new(), Vec::new(), Vec::new());
    let mut count = 0usize;
    for (l, layer) in layers.iter().enumerate() {
        let group = |i: usize| match (layer.nodes[i].transverse, measured[l][i]) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => 2,
        };
        let mut order: Vec<usize> = (0..layer.nodes.len()).filter(|&i| kept[l][i]).collect();
        order.sort_by_key(|&i| group(i)); // stable: Z(0, 0) stays first
        layer_sizes.push(order.len() as i64);
        measured_counts.push(order.iter().filter(|&&i| measured[l][i]).count() as i64);
        for &i in &order {
            number[l][i] = count;
            let (source, relation) = parent[l][i];
            out_parent.push(if l == 0 { 0 } else { number[l - 1][source] as i64 });
            out_mirrored.push(relation == MP || relation == MZ);
            out_transverse.push(layer.nodes[i].transverse);
            out_emitted.push(layer.nodes[i].emitted);
            out_latent.push(layer.nodes[i].latent);
            out_kt.extend(layer.nodes[i].kt);
            if l > 0 {
                for &(source, relation) in &layer.nodes[i].sources {
                    if kept[l - 1][source] {
                        edge_source.push(number[l - 1][source] as i64);
                        edge_target.push(count as i64);
                        edge_relation.push(relation as i64);
                    }
                }
            }
            count += 1;
        }
    }

    let graph = PyDict::new(py);
    graph.set_item("layer_sizes", layer_sizes.into_pyarray(py))?;
    graph.set_item("measured_counts", measured_counts.into_pyarray(py))?;
    graph.set_item("parent", out_parent.into_pyarray(py))?;
    graph.set_item("mirrored", out_mirrored.into_pyarray(py))?;
    graph.set_item("transverse", out_transverse.into_pyarray(py))?;
    graph.set_item("emitted", out_emitted.into_pyarray(py))?;
    graph.set_item("latent", out_latent.into_pyarray(py))?;
    graph.set_item("kt", out_kt.into_pyarray(py).reshape([count, 4])?)?;
    graph.set_item("edge_source", edge_source.into_pyarray(py))?;
    graph.set_item("edge_target", edge_target.into_pyarray(py))?;
    graph.set_item("edge_relation", edge_relation.into_pyarray(py))?;
    Ok(graph)
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(build_graph, module)?)
}
