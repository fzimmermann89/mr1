# %% [markdown]
# # Through-plane flow: fresh spins flow in, saturated spins flow out
#
# With `flow=mr1.ThroughPlaneFlow(velocity)`, every voxel is a stack of spin packets that move along z. Each packet
# is rotated by every pulse where it is when the pulse plays and is received where it is at every ADC sample, so
# spins carry the history of the slices they pass through. Spins flow in from beyond the field of view with their
# initial (relaxed) magnetization. See `mr1.model.flow` for the conventions.

# %%
import math

import matplotlib.pyplot as plt
import torch
from mr2.data import SpatialDimension

import mr1
import mr1.seq as pp
from mr1.library.parts.pulses import rf_spoiling_phases, slice_selective_pulse
from mr1.library.parts.readouts import line_readout

system = pp.Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')
thickness = 5e-3

# %% [markdown]
# ## A saturated band flows downstream
#
# Eight slice-selective saturations at z = 0, 10 ms apart, then a non-selective excitation and a readout along z:
# the projection of a 64 mm column along the flow. The readout field of view is twice the column, so spins that
# flowed out of the column are not aliased.

# %%
rf, gz, _ = slice_selective_pulse(system, math.pi / 2, thickness, duration=2e-3)
crusher = pp.make_trapezoid('z', area=8 / thickness, duration=2e-3, system=system)
column, n = 0.064, 64
readout_fov = 2 * column
gr = pp.make_trapezoid('z', flat_area=n / readout_fov, flat_time=0.64e-3, system=system)
adc = pp.make_adc(n, duration=gr.flat_time, delay=gr.rise_time, system=system)
prephaser = pp.make_trapezoid('z', area=-gr.area / 2 - 0.5 / readout_fov, duration=1e-3, system=system)
saturation = pp.Sequence([pp.Block(rf=rf, gz=gz), pp.Block(gz=crusher), pp.Block(min_duration=5e-3)])
excitation = pp.make_block_pulse(
    math.pi / 2, duration=0.1e-3, delay=system.rf_dead_time, system=system, use='excitation'
)
profile = pp.Sequence(system=system)
for _ in range(8):
    profile += saturation
profile += pp.Sequence([pp.Block(rf=excitation), pp.Block(gz=prephaser), pp.Block(gz=gr, adc=adc)])
profile.definitions['FOV'] = [0.01, 0.01, readout_fov]  # (x, y, z)

z = (torch.arange(n) - n // 2) * readout_fov / n * 1e3
for velocity in (0.0, 0.2, -0.2):  # [m/s]
    model = mr1.PDGSignalModel(
        profile,
        fov=SpatialDimension(column, 0.01, 0.01),  # the column: 64 voxels of 1 mm along z
        slice_samples=8,  # spin packets per voxel
        flow=mr1.ThroughPlaneFlow(velocity),
    )
    (signal,) = model(torch.ones(64, 1, 1), torch.tensor(1.2), torch.tensor(0.2))
    projection = torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(signal.reshape(-1)))).abs()
    plt.plot(z.numpy(), projection.numpy(), label=f'{velocity} m/s')
plt.xlabel('z [mm]')
plt.legend()
plt.title('Saturated at z = 0, then read out along z')
plt.show()

# %% [markdown]
# ## Inflow enhancement in a slice
#
# A spoiled 2D FLASH of a slice with a vessel. Static tissue reaches a saturated steady state; blood that flows into
# the slice is fresher the faster it flows. The maps are a slab of three slice thicknesses, which the fresh blood
# flows into from below.

# %%
fov, n = 0.1, 32
rf, gz, gz_rewind = slice_selective_pulse(system, math.radians(30), thickness)
readout = line_readout(system, fov=fov, n_readout=n, flat_time=1.6e-3)
spoiler = pp.make_trapezoid('z', area=4 / thickness, system=system)
flash = pp.Sequence(system=system)
phases = rf_spoiling_phases(117)
for line in range(-8, n):  # 8 dummy repetitions
    phase = next(phases)
    gy = pp.make_trapezoid('y', area=(max(line, 0) - n // 2) / fov, duration=1e-3, system=system)
    excite = pp.Sequence([pp.Block(rf=rf.replace(phase_offset=phase), gz=gz), pp.Block(gz=gz_rewind)])
    labels = (pp.make_label('LIN', max(line, 0)), pp.make_label('NAV', line < 0))
    flash += excite + readout.line(gy, spoiler, labels, phase=phase)
flash.definitions['FOV'] = [fov, fov, thickness]

yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
body = ((yy**2 + xx**2) < 0.8).float()
vessel = ((yy**2 + (xx - 0.3) ** 2) < 0.05).float()
t1 = torch.where(vessel > 0, 1.6, 1.2)[None]  # blood, tissue [s]
t2 = torch.where(vessel > 0, 0.2, 0.08)[None]
images = {}
for velocity in (0.0, 0.05, 0.3):  # [m/s]
    model = mr1.PDGSignalModel(
        flash,
        fov=SpatialDimension(3 * thickness, fov, fov),
        slice_samples=24,
        flow=mr1.ThroughPlaneFlow(velocity * vessel),  # plug flow in the vessel, a map (y, x)
    )
    kdata = model.kdata(body[None], t1, t2)
    image = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(kdata.data[0, 0, 0], dim=(-2, -1))), dim=(-2, -1))
    images[velocity] = image.abs()
    ratio = images[velocity][vessel > 0].mean() / images[velocity][(body - vessel) > 0].mean()
    print(f'{velocity} m/s: vessel / tissue {ratio:.2f}')
figure, axes = plt.subplots(1, 3, figsize=(9, 3))
largest = max(float(image.max()) for image in images.values())
for axis, (velocity, image) in zip(axes, images.items(), strict=True):
    axis.imshow(image.numpy(), cmap='gray', vmin=0, vmax=largest)
    axis.set_title(f'{velocity} m/s')
    axis.axis('off')
plt.show()
