# %% [markdown]
# # Hyperpolarized 13C: metabolite-selective imaging with a spectral-spatial pulse
#
# After an injection of hyperpolarized [1-13C]pyruvate, cells convert it to lactate. A
# spectral-spatial pulse excites one slice of one metabolite at a time, so a single-shot EPI
# readout after each pulse gives one image per metabolite and time point.
#
# The simulation carries one pool per metabolite. Each pool has its chemical shift, starts at
# its hyperpolarized magnetization and relaxes towards (almost) nothing; the exchange moves
# longitudinal magnetization from pyruvate to lactate. Every pulse rotates every pool by the
# exact rotation of its RF and gradient shape, so the spectral and the slice profile, and what
# each pulse uses up of the non-renewable magnetization, come out of the sequence itself.

# %%
import math

import matplotlib.pyplot as plt
import mr2
import numpy as np
import torch
from mr2.data import SpatialDimension

import mr1
import mr1.seq as pp
from mr1.pdg import Voxels, lower
from mr1.pdg.pulses import pulse_rotations

# %% [markdown]
# ## A 13C system
#
# Pulseq gradients are in Hz/m and RF amplitudes in Hz, so the simulation does not care about
# the nucleus. The system limits do: 40 mT/m are a quarter of the 1H value in Hz/m.

# %%
system = pp.Opts(max_grad=40, grad_unit='mT/m', max_slew=170, slew_unit='T/m/s', gamma=10.7084e6, b0=3.0)
lactate_shift = 12.2e-6 * system.larmor_frequency  # 392 Hz from pyruvate at 3 T
slice_thickness = 20e-3

# %% [markdown]
# ## A flyback spectral-spatial pulse
#
# Four slice-selective sub-pulses with binomial weights 1-3-3-1, one per period. On resonance
# they add up. With a period of 3 / (2 shift), consecutive sub-pulses cancel for the other
# metabolite. Flyback lobes between the sub-pulses rewind the slice-select gradient.
# The whole pulse is one RF event with an arbitrary gradient, as a Pulseq file would hold it.

# %%
FLAT, RAMP, RF_DWELL, GRAD_DWELL = 6e-4, 2e-4, 1e-5, 1e-5  # sub-pulse and its gradient ramps, sample spacings [s]
AMPLITUDE = 3 / FLAT / slice_thickness  # slice-select gradient [Hz/m] for a time-bandwidth product of 3


def spectral_spatial_pulse(flip_angle: float, freq_offset: float) -> pp.Block:
    """Get the block of the pulse; its carrier is ``freq_offset`` [Hz] from the pyruvate resonance."""
    weights = (1.0, 3.0, 3.0, 1.0)
    period = round(3 / (2 * lactate_shift) / RF_DWELL) * RF_DWELL
    area = AMPLITUDE * (FLAT + RAMP)
    flyback = period - FLAT - 2 * RAMP
    corners, values, signal = [0.0], [0.0], []
    for i, weight in enumerate(weights):
        begin = i * period
        corners += [begin + RAMP, begin + RAMP + FLAT, begin + 2 * RAMP + FLAT]
        values += [AMPLITUDE, AMPLITUDE, 0.0]
        time = (torch.arange(round(FLAT / RF_DWELL)) + 0.5) * RF_DWELL - FLAT / 2
        lobe = torch.sinc(3 * time / FLAT) * (0.54 + 0.46 * torch.cos(2 * math.pi * time / FLAT))
        signal += [torch.zeros(round(RAMP / RF_DWELL)), weight * lobe, torch.zeros(round(RAMP / RF_DWELL))]
        if i < len(weights) - 1:
            corners += [corners[-1] + RAMP, begin + period - RAMP, begin + period]
            values += [-area / (flyback - RAMP), -area / (flyback - RAMP), 0.0]
            signal.append(torch.zeros(round(flyback / RF_DWELL)))
    centers = (np.arange(round(corners[-1] / GRAD_DWELL)) + 0.5) * GRAD_DWELL
    waveform = torch.as_tensor(np.interp(centers, corners, values))
    delay = system.rf_dead_time  # of the pulse and of its gradient
    gz = pp.make_arbitrary_grad('z', waveform, first=0.0, last=0.0, delay=delay, dwell=GRAD_DWELL, system=system)
    samples = torch.cat(signal)
    rf = pp.make_arbitrary_rf(
        samples,
        flip_angle,
        delay=delay,
        dwell=RF_DWELL,
        center=len(samples) * RF_DWELL / 2,
        freq_offset=freq_offset,
        use='excitation',
        system=system,
    )
    return pp.Block(rf=rf, gz=gz)


# %% [markdown]
# The response of the pulse over position and frequency, from the rotation that the simulation
# applies: `pulse_rotations` gives the Cayley-Klein parameters of every pulse at every voxel.

# %%
z = torch.linspace(-30e-3, 30e-3, 61)
frequency = torch.linspace(-500, 500, 201)
grid_z, grid_f = (x.flatten() for x in torch.meshgrid(z, frequency, indexing='ij'))
ones = torch.ones_like(grid_z)
probe = Voxels(
    m0=ones,
    r1=0 * ones,
    r2=0 * ones,
    r2dash=0 * ones,
    d=0 * ones,
    b0=grid_f,
    b1=ones.to(torch.complex64),
    pos=torch.stack((grid_z, 0 * ones, 0 * ones), 1),
    coil=ones[None].to(torch.complex64),
    nyquist=torch.full((3,), math.inf),
    voxel_shape='point',
)
pulse_only = pp.Sequence([spectral_spatial_pulse(math.radians(90), 0.0)], system=system)
a, b = pulse_rotations(lower(pulse_only), probe)
transverse = (2 * a.conj() * b).abs().reshape(len(z), len(frequency))  # |Mxy| after the pulse, from Mz = 1

plt.figure(figsize=(6, 3.5))
plt.imshow(transverse, extent=(-500, 500, -30, 30), aspect='auto', cmap='gray', vmin=0, vmax=1)
plt.axvline(lactate_shift, color='tab:orange', linestyle=':')
plt.axvline(0, color='tab:blue', linestyle=':')
plt.xlabel('frequency from the carrier [Hz]')
plt.ylabel('z [mm]')
plt.title('|Mxy| after the spectral-spatial pulse')
plt.colorbar()
plt.show()

# %% [markdown]
# ## The dynamic sequence
#
# Each time point excites pyruvate with a small and lactate with a larger flip angle. The
# receiver follows the excited metabolite: every ADC has its frequency offset, and a phase offset
# that continues the carrier from line to line (an ADC event starts its carrier phase anew).
# Without it, lactate would be displaced by several pixels along the phase encoding of the EPI.
# The labels sort the readouts: `REP` counts time points, `SET` metabolites, `LIN` the EPI lines.

# %%
n, fov, dwell = 16, 0.16, 5e-5
time_points, shot_spacing = 12, 1.5
flip_angles = {'pyruvate': math.radians(10), 'lactate': math.radians(40)}
carriers = {'pyruvate': 0.0, 'lactate': lactate_shift}

dk = 1 / fov
readout = pp.make_trapezoid('x', flat_area=n * dk, flat_time=n * dwell, system=system)
readout_back = pp.scale_grad(readout, -1)
blip = pp.make_trapezoid('y', area=dk, system=system)
prephaser_x = pp.make_trapezoid(
    'x', area=-float(readout.amplitude * readout.rise_time) / 2 - (n / 2 + 0.5) * dk, system=system
)
prephaser_y = pp.make_trapezoid('y', area=-(n // 2) * dk, system=system)
slice_rephaser = pp.make_trapezoid('z', area=-AMPLITUDE * (FLAT + RAMP) / 2, system=system)  # half a sub-pulse lobe
spoiler = pp.make_trapezoid('z', area=600.0, system=system)
line_spacing = float(readout.duration + blip.duration)

sequence = pp.Sequence(system=system)
sequence.definitions['FOV'] = [fov, fov, slice_thickness]
for time_point in range(time_points):
    for metabolite, name in enumerate(carriers):
        start = len(sequence)
        sequence.append(spectral_spatial_pulse(flip_angles[name], carriers[name]))
        sequence.add_block(prephaser_x, prephaser_y, slice_rephaser)
        for line in range(n):
            adc = pp.make_adc(
                n,
                dwell=dwell,
                delay=readout.rise_time,
                freq_offset=carriers[name],
                phase_offset=2 * math.pi * carriers[name] * line * line_spacing,
                system=system,
            )
            labels = [pp.make_label('REP', time_point), pp.make_label('SET', metabolite), pp.make_label('LIN', line)]
            sequence.add_block(readout if line % 2 == 0 else readout_back, adc, *labels)
            sequence.add_block(blip)
        sequence.add_block(spoiler)
        shot = sum(float(block.duration) for block in sequence[start:])
        sequence.add_block(pp.make_delay(shot_spacing - shot))
print(sequence)

# %% [markdown]
# ## The phantom
#
# An ellipsoid of hyperpolarized pyruvate with two inserts that convert it to lactate at different
# rates. Lactate starts without magnetization, and the thermal equilibrium `m0` of both pools
# is negligible. The grid resolves the slice with several voxels along z and extends beyond
# it: the edges of the slice profile see smaller flip angles and keep their magnetization longer.
# The object varies along z: `SimPhantom` stores maps that are constant along an axis with a single
# voxel there, which would leave the slice unresolved.

# %%
nz = 9
zz, yy, xx = torch.meshgrid(
    torch.linspace(-1, 1, nz), torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij'
)
body = ((yy**2 + xx**2) / 0.8 + (zz / 1.5) ** 2 < 1).float()
fast = (((yy + 0.35) ** 2 + (xx + 0.3) ** 2) < 0.08).float() * body
slow = (((yy - 0.35) ** 2 + (xx - 0.3) ** 2) < 0.08).float() * body
conversion = 0.08 * fast + 0.02 * slow  # kPL [1/s]

phantom = mr1.SimPhantom.from_pools(
    {
        'pyruvate': mr1.Pool(initial=body, t1=30.0, t2=0.6),
        'lactate': mr1.Pool(t1=25.0, t2=0.6, chemical_shift=lactate_shift),
    },
    exchange={('pyruvate', 'lactate'): conversion},
    fov=SpatialDimension(3 * slice_thickness, fov, fov),
)

# %% [markdown]
# ## Simulate and reconstruct
#
# The data come as `mr2.data.KData`, sorted by the labels, with the trajectory of the sequence: the
# reconstruction of mr2 knows from it that odd EPI lines run backwards.

# %%
kdata = mr1.simulate(sequence, phantom)
image = mr2.algorithms.reconstruction.DirectReconstruction(kdata, csm=None)(kdata)
images = image.data.abs().reshape(len(carriers), time_points, n, n)  # (metabolite, time point, y, x)
pyruvate, lactate = images

mid = nz // 2  # the central slice of the phantom, for the plots
time = torch.arange(time_points) * 2 * shot_spacing
figure, axes = plt.subplots(1, 3, figsize=(11, 3.3))
axes[0].imshow(pyruvate[0], cmap='gray')
axes[0].set_title('pyruvate, first time point')
axes[1].imshow(lactate[4], cmap='gray')
axes[1].set_title(f'lactate after {time[4]:.0f} s')
for axis in axes[:2]:
    axis.axis('off')
axes[2].plot(time, (pyruvate * body[mid]).sum((-2, -1)) / body[mid].sum(), label='pyruvate, body')
axes[2].plot(time, (lactate * fast[mid]).sum((-2, -1)) / fast[mid].sum(), label='lactate, kPL = 0.08 / s')
axes[2].plot(time, (lactate * slow[mid]).sum((-2, -1)) / slow[mid].sum(), label='lactate, kPL = 0.02 / s')
axes[2].set_xlabel('time [s]')
axes[2].set_ylabel('mean signal')
axes[2].legend()
plt.tight_layout()
plt.show()
