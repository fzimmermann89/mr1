# %% [markdown]
# # Quickstart: simulate a Pulseq FLASH and reconstruct it with mr2
#
# `mr1.seq` builds sequences with pypulseq's function names. A `mr1.seq.Sequence` is a list of
# blocks that mirrors the Pulseq blocks one to one; it can also be read from a `.seq` file.
# An mr2 signal model simulates it with phase distribution graphs and returns
# k-space data or `mr2.data.KData`, which any mr2 reconstruction accepts.

# %%
import math

import matplotlib.pyplot as plt
import mr2
import torch

import mr1
import mr1.seq as pp

# %% [markdown]
# ## A 2D FLASH sequence

# %%
fov, n = 0.2, 64
system = pp.Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')
sequence = pp.Sequence(system=system)
rf = pp.make_block_pulse(math.radians(10), duration=0.2e-3, system=system, use='excitation')
dk = 1 / fov
gx = pp.make_trapezoid('x', flat_area=n * dk, flat_time=3.2e-3, system=system)
adc = pp.make_adc(n, duration=gx.flat_time, delay=gx.rise_time, system=system)
gx_pre = pp.make_trapezoid('x', area=-gx.area / 2 - dk / 2, duration=1e-3, system=system)
spoil = pp.make_trapezoid('x', area=4 * n * dk, duration=2e-3, system=system)
for line in range(n):
    gy = pp.make_trapezoid('y', area=(line - n // 2) * dk, duration=1e-3, system=system)
    gy_rewind = pp.make_trapezoid('y', area=-(line - n // 2) * dk, duration=1e-3, system=system)
    phase = math.radians(0.5 * 117 * (line**2 + line + 2)) % (2 * math.pi)  # RF spoiling
    sequence.add_block(rf.replace(phase_offset=phase))
    sequence.add_block(gx_pre, gy)
    sequence.add_block(gx, adc.replace(phase_offset=phase), pp.make_label('LIN', line))
    sequence.add_block(gy_rewind, spoil)
sequence.definitions['FOV'] = [fov, fov, 5e-3]  # the encoding FOV; the simulation reads it

# or: pp.Sequence.read('flash.seq'), pp.Sequence.from_pypulseq(seq), or a sequence from examples/sequences
print(sequence)
print(sequence[0], sequence[2])
print(sequence[2].gx)

# %% [markdown]
# ## Two tissues, simulated by the signal model
#
# Maps broadcast to `(*tissues, z, y, x)`; leading dimensions are tissue
# components whose signals add up (partial volume). SI units throughout.

# %%
yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
outer = ((yy**2 + xx**2) < 0.8).float()
inner = ((yy**2 + (xx - 0.2) ** 2) < 0.15).float()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
m0 = torch.stack((outer - inner, inner))[:, None].to(device)  # (tissues, z, y, x)
t1 = torch.tensor([1.0, 0.3], device=device)[:, None, None, None]
t2 = torch.tensor([0.1, 0.05], device=device)[:, None, None, None]

model = mr1.PDGSignalModel(sequence).to(device)  # the maps lie on the encoding grid of the sequence
(kspace,) = model(m0, t1, t2, t2dash=torch.tensor(0.05, device=device), b0=5 * yy[None].to(device))
kdata = model.kdata(m0, t1, t2)  # the same simulation, wrapped as mr2 KData
image = mr2.algorithms.reconstruction.DirectReconstruction(kdata, csm=None)(kdata)
plt.imshow(image.data[0, 0, 0].abs().cpu().numpy(), cmap='gray')
plt.title('Simulated FLASH')
plt.show()
