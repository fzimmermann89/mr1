# mr1

A differentiable implementation of [Pulseq](https://pulseq.github.io/) on PyTorch tensors, with a fast
MR simulation by phase distribution graphs (PDG). mr1 builds on [mr2](https://github.com/fzimmermann89/mr2), the
PyTorch MR reconstruction framework: the simulation returns mr2 `KData` if asked, takes mr2 `CsmData`,
and builds phantoms from mr2's Brainweb data.

- **`mr1.seq`**: a new Pulseq implementation with the function names of
  [pypulseq](https://github.com/imr-framework/pypulseq) (`import mr1.seq as pp`). A sequence is a list of
  blocks whose times, amplitudes and phases are tensors, so a sequence can be optimized with any PyTorch
  optimizer. It reads and writes `.seq` files, converts pypulseq sequences, and checks the timing,
  gradient limits and Siemens interpreter rules.
- **`mr1.library`**: 14 ready-made sequences (radial, spiral, EPI, T1/T2/T2*/T1rho mapping, cardiac MR
  fingerprinting), ported from [mrseq](https://github.com/PTB-MR/mrseq) and built from reusable parts.
- **`mr1.PDGSignalModel`**: simulates a sequence on tissue maps (M0, T1, T2, T2', diffusion, B0, B1,
  coil sensitivities) with phase distribution graphs ([Endres et al. 2024](https://doi.org/10.1002/mrm.30055)),
  as introduced by [MRzero](https://github.com/MRsources/MRzero-Core). It returns k-space data, or
  mr2 `KData` (`model.kdata(...)`) for any mr2 reconstruction. Gradients flow to the sequence and to the
  maps. The simulation runs on CPU and CUDA with `torch.compile`; the prepass that builds the phase graph
  is written in Rust.

## Installation

```bash
uv pip install -e .              # builds the Rust extension with maturin; needs a Rust toolchain
uv pip install -e '.[pypulseq]'  # with Sequence.from_pypulseq
uv pip install -e '.[dev]'       # with tests, notebooks and linters
```

## Example

An inversion-recovery FLASH, composed from the parts of `mr1.library` like lists of blocks. The TE is measured
on the blocks instead of being computed by hand, and the inversion time is a tensor whose gradient flows through
the block timing and the simulation (about 30 s on a CPU):

```python
import math

import torch

import mr1
import mr1.seq as pp
from mr1.library.parts.preparations import inversion_prep
from mr1.library.parts.pulses import slice_selective_pulse
from mr1.library.parts.readouts import line_readout
from mr1.library.parts.timing import echo_time, fill_delay, wait

system = pp.Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')
fov, n, thickness, tr = 0.2, 32, 5e-3, 3.0
ti = torch.tensor(0.4, requires_grad=True)  # inversion time [s], a tensor with a gradient

inversion, since_inversion = inversion_prep(system)  # a part: adiabatic inversion + spoiler, a Sequence
rf, gz, gz_rewind = slice_selective_pulse(system, math.radians(10), thickness)  # events
excitation = pp.Sequence([pp.Block(rf=rf, gz=gz), pp.Block(gz=gz_rewind)])
readout = line_readout(system, fov=fov, n_readout=n, flat_time=3.2e-3)  # readout gradient, ADC, pre-phaser
spoiler = pp.make_trapezoid('z', area=4 / thickness, system=system)


def line(index: int) -> pp.Sequence:
    """Phase encoding, readout and spoiler of one k-space line."""
    gy = pp.make_trapezoid('y', area=(index - n // 2) / fov, duration=1e-3, system=system)
    return readout.line(gy, spoiler, (pp.make_label('LIN', index),))


print(f'TE {echo_time(excitation + line(0)) * 1e3:.2f} ms')  # measured on the blocks, no bookkeeping
center = excitation.rf_times().excitation[0]
ti_delay = pp.round_to_raster(ti - since_inversion - center, system.block_duration_raster)  # straight-through
seq = pp.Sequence(system=system)
for index in range(n):
    repetition = inversion + wait(ti_delay) + excitation + line(index)  # Sequences compose like lists
    seq += repetition + wait(fill_delay(tr, repetition.duration, system, 'TR'))
seq.definitions['FOV'] = [fov, fov, thickness]
print(seq.check())  # timing, gradient limits and Siemens interpreter rules; [] if all pass
seq.write('ir_flash.seq')  # the repetitions share their events; the file stores each once

model = mr1.PDGSignalModel(seq)  # shaped pulses: the adiabatic inversion and the slice profile
(kspace,) = model(torch.ones(1, 1, n, n), torch.tensor(1.0), torch.tensor(0.1))  # m0, T1, T2 [s]
kspace.abs().square().sum().backward()
print(ti.grad)  # d signal energy / d TI, through the simulation and the block timing
```

Compared with pypulseq: there is no event library or block-duration table to keep in sync. Parts are
`Sequence`s returned by functions and added with `+`, durations (`seq.duration`, `block.duration`) are live
tensors, and the timing is measured with `seq.rf_times()`, `seq.adc_times()` and `echo_time(...)`. A
ready-made sequence is one call, e.g. `radial_flash(n_spokes=64, te=4e-3)` from `mr1.library`, and
`pp.Sequence.read('file.seq')` or `pp.Sequence.from_pypulseq(seq)` bring in existing sequences.

[examples/quickstart.py](examples/quickstart.py) simulates and reconstructs a two-tissue phantom with mr2, and
[examples/optimize_flip_angles.py](examples/optimize_flip_angles.py) optimizes the refocusing angles of an
echo train through the simulation.

## Differentiable sequences

Every numeric event field is a tensor, and the event makers keep tensor arguments (times, areas, flip angles) as
tensors. Rounding to a raster time (`pp.round_to_raster`) passes gradients straight through. A block lasts
until its last event ends, at least `min_duration`, so timing changes propagate to `seq.duration`.

To optimize timing without raster steps, build the sequence on `pp.Opts.continuous()` (no raster times) and
put the result on a scanner's rasters with `seq.snap(system)` before writing it. Pulses and arbitrary gradients then
need an explicit `dwell`, their sample spacing:

```python
te = torch.tensor(4e-3, requires_grad=True)
seq = my_sequence(te, system=pp.Opts.continuous())
# ... optimize te through mr1.PDGSignalModel ...
seq.snap(pp.Opts()).write('optimized.seq')
```

The library sequences take their times, such as `te` and `tr`, as tensors, e.g.
`radial_flash(tr=torch.tensor(8e-3, requires_grad=True))`. They need a system with rasters, and round straight-through.

Besides `backward`, the simulation works with `torch.func` and forward-mode autograd. `jacrev` runs the
adjoint once per output; `jvp` and `jacfwd` differentiate the forward pass itself, the better choice for many
samples and few parameters, e.g. for a Cramér-Rao bound. Forward mode nests and can be differentiated in
reverse (`grad` of `jacfwd`, a Hessian as `jacrev(jacfwd(f))`). The adjoint cannot be differentiated again:
`torch.func.hessian` and a double `backward` raise.
The trajectory of `model.kdata(...)` stays attached to the sequence; mr2 does not yet differentiate with
respect to it, so pass `DirectReconstruction` a density compensation of the detached trajectory,
`DcfData.from_traj_voronoi(kdata.traj.detach())`.

## Slice profiles

A voxel is simulated at its center, so a 2D map sees every slice-selective pulse as at the slice center. With
`slice_samples`, every voxel is simulated at several positions along z, spread over its thickness `fov.z / z`,
which resolves the slice profile of every pulse. The slab should extend beyond the slice:

```python
model = mr1.PDGSignalModel(seq, fov=SpatialDimension(3 * thickness, fov, fov), slice_samples=32)
```

`model.kdata(...)` and `mr1.simulate` return mr2 `KData` whose header holds the start of every readout
(`header.acq_info.acquisition_time_stamp`, from the start of the sequence [s]) and its dwell time
(`header.acq_info.sample_time_us`).

## RF pulse design

`mr1.seq.rf` designs pulses and verifies them, in torch:

- `rf.slr`: Shinnar-Le Roux pulses (as sigpy's `dzrf`) for excitation, refocusing, inversion and saturation, with
  linear-phase (least squares, windowed sinc), minimum- or maximum-phase filters; differentiable with respect to the
  flip angle.
- `rf.small_tip`: a fit to any target profile in the small-tip approximation, by regularized least squares;
  differentiable with respect to target, weights, offsets and regularization.
- `rf.spsp`: spectral-spatial excitation, a flip angle per frequency band in a slice (e.g. one metabolite of
  hyperpolarized 13C), on a flyback or echo-planar gradient, as the toolbox of Kerr and Larson: the sampling
  frequency, the spectral filter (minimum, maximum or linear phase, or given taps), VERSE onto the ramps, the
  spectral correction and the rewinder. Its parts are public: `rf.spectral_filter`, `rf.alias_bands`,
  `rf.spectral_correction`, `rf.verse`.
- `rf.slice_select`: the slice-select gradient and rephaser of any pulse, on any channel.
- `rf.profile`: the exact rotation of a shaped pulse with its gradients, off-resonance and B1, as the model
  simulates it.

Profiles are complex flip angles θ·exp(iφ) with φ the RF phase, in Pulseq's sense (see Conventions), referenced to
the pulse center: the middle of linear-phase pulses, the isodelay of the others.

```python
rf = pp.rf.slr(math.radians(90), 2e-3, time_bw_product=6, filter_type='min')
rf, gz, gz_rephase = pp.rf.slice_select(rf, 5e-3, time_bw_product=6)
z = torch.linspace(-0.01, 0.01, 201, dtype=torch.float64)  # [m]
profile = pp.rf.profile(rf, gz, position=torch.stack((z, 0 * z, 0 * z), -1))
profile.flip_angle, profile.phase, profile.mxy, profile.mz, profile.refocusing

passband, stopband = z.abs() <= 2.5e-3, z.abs() >= 4.5e-3  # a custom profile
rf = pp.rf.small_tip(
    math.radians(10) * passband,
    5e5 * z,
    5.12e-3,  # offsets G·z [Hz]
    weight=(passband | stopband).double(),
    dwell=1e-5,
)

# lactate (395 Hz above pyruvate at 3 T) at 30°, in a 2 cm slice; pyruvate, its hydrate, alanine and
# bicarbonate not at all: bands [Hz] with a flip angle and its ripple [rad]
system = pp.Opts(max_grad=32, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s', gamma=10.7084e6, b0=3)
lactate = pp.rf.Band(375, 415, math.radians(30), math.radians(1.5))
others = [pp.rf.Band(f - 20, f + 20, 0, math.radians(0.3)) for f in (0, 260, 185, -320)]
pulse = pp.rf.spsp([lactate, *others], 20e-3, system=system)  # .rf, .gradient (with the rewinder), .taps
```

## Pools: chemical shift, exchange and hyperpolarization

The tissue components of a voxel can be pools, e.g. the metabolites of a hyperpolarized 13C experiment. Each pool
has its `chemical_shift`, starts at its `initial` magnetization and relaxes towards its `m0`; `exchange` moves
longitudinal magnetization between the pools of a voxel:

```python
phantom = mr1.SimPhantom.from_pools(
    {
        'pyruvate': mr1.Pool(initial=body, t1=30.0, t2=0.6),  # hyperpolarized: m0 is negligible
        'lactate': mr1.Pool(t1=25.0, t2=0.6, chemical_shift=392.0),
    },
    fov=fov,
    exchange={('pyruvate', 'lactate'): conversion},  # rate [1/s], a scalar or a map
)
kdata = mr1.simulate(sequence, phantom)
```

Every pulse rotates every pool by the rotation of its RF and gradient shape at the off-resonance of the pool, so
spectrally selective pulses act as they are played. Transverse magnetization does not transfer between pools: a
pool loses it at the rate to pools of another chemical shift (slow exchange). Relaxation and exchange during the
pulses are neglected unless the pulses are split (`max_pulse_segment`).

For two pools at equilibrium, pass `exchange_rate=k01` to `PDGSignalModel`. The forward rate in s⁻¹
can be a scalar or a spatial map. The reverse rate follows detailed balance,
`k10 = k01 * abs(m0[0]) / abs(m0[1])`. Exchanging pools must share B0 and T2′. Use the
`chemical_shift` map for pool-specific resonance offsets.

Use `adc` for isotropic diffusion, or pass `diffusion_tensor=D` to `PDGSignalModel` for anisotropic
diffusion. The final two dimensions of `D` form a symmetric positive semidefinite 3×3 matrix
in (z, y, x) coordinates, in m²/s. The leading dimensions broadcast over the tissue maps.
Each pathway accumulates a b-matrix and attenuates by `exp(-sum(B * D))`. The rate and tensor
support gradients. The prepass estimates state importance with independent pools and zero
diffusion for tensor maps. Use `Pruning.none()` on short sequences to check pruning accuracy.

## Convergence

Pruning, `slice_samples` and `max_pulse_segment` trade accuracy for speed, and how much depends on the sequence.
`mr1.model.check_convergence` simulates ladders of these settings, from loose to tight, and compares the complex signal of
every ADC with the tightest setting and, if given, with an independent reference (e.g. another simulator), for all
components together and for each one (e.g. each metabolite):

```python
report = mr1.model.check_convergence(
    seq,
    maps,  # the arguments of PDGSignalModel by name, e.g. m0, t1, t2, initial, chemical_shift
    ladders={
        'pruning': [Pruning(), Pruning(1e-3, 1e-3, 300, 1e-5), Pruning(1e-4, 1e-4, 600, 1e-7)],
        'slice_samples': [1, 3],
    },
    components={'pyruvate': 0, 'lactate': 1},
    reference=other_simulator_signal,  # ADC samples in time order, or a dict by component
    voxel_shape='point',
)
print(report)
```

Errors are relative to the strongest ADC of each component, so a suppressed metabolite or a nulled echo neither
inflates nor hides them, and the phase of ADCs below `phase_floor` of the strongest is not reported. The error of
the tightest setting from the reference is what no setting of the ladders reduces: a looser setting whose
difference from the tightest is below it is `'within reference error'`; one whose difference from the reference is
less than half that of the tightest setting is `'closer to reference'` (the reference makes the same approximation,
or the tightest setting is wrong); a ladder whose last step exceeds `tolerance` marks the tightest setting as unconverged.

## RF shims: multichannel transmit

A block can hold an RF shim (Pulseq 1.5.1's RF_SHIMS extension, MATLAB's `mr.makeRfShim`): one complex weight per
transmit channel for the pulse of the block. `Sequence.read` and `write` keep them. Give the model the transmit
field of each channel, and every pulse sees `relative_b1 · Σ_c w_c · transmit[c]`; a pulse without a shim plays
every channel with weight 1:

```python
seq.add_block(rf, gz, pp.make_rf_shim([1, cmath.exp(2j * math.pi / 3)]))
model = mr1.PDGSignalModel(seq, transmit=b1_maps)  # (channels, z, y, x), complex
```

The phase of a weight adds to the pulse phase, as for MATLAB Pulseq. The simulation is differentiable with respect
to the weights and the transmit maps. Without `transmit`, one-channel shims scale the pulses and others are ignored
with a warning.

## Inspecting the magnetization

For debugging, `inspect` returns the magnetization of the voxels nearest to some positions at named checkpoints:
before or after a pulse, at an ADC sample, or at a time after a pulse center. It simulates only those voxels, so
the signal and the cost of the ordinary simulation stay as they are:

```python
from mr1.inspection import Checkpoint

model = mr1.PDGSignalModel(sequence, fov=phantom.fov, pruning=mr1.pdg.Pruning.none())
state = model.inspect(
    [Checkpoint.before(0), Checkpoint.after(0), Checkpoint.at(0, 0.01, name='echo')],
    positions=torch.tensor([[0.0, 0.0, 0.0]]),  # (z, y, x) [m]
    **phantom.maps(),
)
mx, my, mz = state['echo'].unbind(-1)  # every pool or tissue component at every position
pathways = state.pathways_at('echo')  # the PDG states behind it: k, τ, amplitude and contribution of each
```

`Mx`, `My` and `Mz` are the physical magnetization, relative to `m0` and in the sense of the sequence (a 90° pulse of
phase 0 turns `Mz` into `My`), as a Bloch simulation would show it; `mr1.inspection.Inspector` is the interface for
any backend. The pathways are the engine's decomposition of it. With pruning, states that do not matter for the
signal are missing from the magnetization: inspect with `Pruning.none()` where the sequence is short enough.

## Conventions

For opt-in magnetization-density integration, prescribed compartment bolus input
and washout, and independently specified receiver noise, see
[physical signal units and input](docs/physical_signal.md) and the
[small CPU example](examples/hyperpolarized_compartment.py).

RF and ADC events mean what Pulseq defines: a pulse is `signal · exp(i (phase offset + 2π f t))` with `t` from the
start of its shape (a phase ramp of the shape is a frequency offset), and the receiver demodulates with
`exp(−i (phase offset + 2π f t))` with `t` from the start of the ADC. Pulseq's spins, like raw scanner data, precess
as `exp(+2πi (f t + k·r))`. The simulation returns the conjugate, `exp(−2πi (f t + k·r))`: k-space as
`mr2.data.KData` holds it (mr2 conjugates scanner data when reading them). A constant receiver phase of π/2 makes a
pulse about x give a real, positive signal. The phase of `relative_b1` adds to the pulse phase.

## Documentation

- [docs/migrating_from_pypulseq.md](docs/migrating_from_pypulseq.md): how `mr1.seq` differs from pypulseq,
  and a checklist for porting scripts.
- [docs/library.md](docs/library.md): the sequence library, its building blocks and the differences from mrseq.

## License

BSD-3-Clause, see [LICENSE](LICENSE). Parts follow pypulseq ([LICENSES/MIT.txt](LICENSES/MIT.txt))
and mrseq ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).
