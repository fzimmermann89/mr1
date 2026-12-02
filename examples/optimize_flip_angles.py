# %% [markdown]
# # Optimizing flip angles through the simulation
#
# A `mr1.seq.Sequence` is a list of blocks, like a Pulseq file, and every
# parameter is a tensor. The signal model computes the phase graph and the
# execution plan once; afterwards block parameters and tissue maps stay
# differentiable, so a sequence can be optimized with any PyTorch optimizer.
# Here we flatten the signal of a spin-echo train by optimizing its
# refocusing angles.

# %%
import math

import matplotlib.pyplot as plt
import torch

import mr1
from mr1.pdg import Pruning
from mr1.seq import Opts, Sequence, make_adc, make_block_pulse, make_trapezoid

# %%
echoes, spacing, rf_duration, ramp = 32, 8e-3, 1e-4, 1e-4
crusher_time = (spacing - rf_duration - 1e-5) / 2 - 2 * ramp
system = Opts(rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)  # pypulseq's defaults, no dead times
crusher = make_trapezoid('x', area=200.0, flat_time=crusher_time, rise_time=ramp, system=system)
prephaser = make_trapezoid(
    'x', area=200.0, flat_time=spacing / 2 - rf_duration - 2 * ramp, rise_time=ramp, system=system
)
sequence = Sequence(system=system)
sequence.add_block(
    make_block_pulse(math.pi / 2, duration=rf_duration, phase_offset=math.pi / 2, use='excitation', system=system)
)
sequence.add_block(prephaser)
for _ in range(echoes):
    sequence.add_block(make_block_pulse(math.radians(120), duration=rf_duration, use='refocusing', system=system))
    sequence.add_block(crusher)
    sequence.add_block(make_adc(1, dwell=1e-5, system=system))  # one sample at the echo
    sequence.add_block(crusher)
sequence.definitions['FOV'] = [0.01, 0.01, 0.01]
tissue = {'m0': torch.ones(1, 1, 1), 't1': torch.tensor(1.0), 't2': torch.tensor(0.08)}
model = mr1.PDGSignalModel(sequence, pruning=Pruning(min_emitted_signal=1e-3, min_latent_signal=1e-3))
initial = model(**tissue)[0].abs().flatten()

# %%
refocusing = [block.rf for block in sequence if block.rf is not None and block.rf.use == 'refocusing']
unit = refocusing[0].signal.detach() / refocusing[0].signal.detach().abs().max()  # pulse shape of peak 1
angles = torch.full((echoes,), math.radians(120), requires_grad=True)
optimizer = torch.optim.Adam([angles], lr=0.02)
target = 0.3
for _ in range(200):
    for rf, angle in zip(refocusing, angles, strict=True):
        rf.signal = unit * (angle / (2 * math.pi * rf_duration))  # a new graph from the leaf in every step
    signal = model(**tissue)[0].abs().flatten()
    loss = (signal - target).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f'loss {loss.item():.2e}')

# %%
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
a.plot(initial.detach().numpy(), label='120° refocusing')
a.plot(signal.detach().numpy(), label='optimized')
a.axhline(target, color='gray', ls=':')
a.set_xlabel('echo')
a.legend()
b.plot(torch.rad2deg(angles.detach()).numpy())
b.set_xlabel('echo')
b.set_ylabel('refocusing angle [°]')
plt.show()
