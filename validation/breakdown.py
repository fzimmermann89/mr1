"""Time the stages of an mr1 simulation of a .seq file: read, lower, voxels, prepass and plan, execute (twice).

Usage: python breakdown.py PHANTOM.pt SEQ_FILE [--shaped]

PHANTOM.pt is a dict of tensors in the layout of MRzero's voxel grid phantoms, (x, y, z): ``PD``, ``T1``,
``T2``, ``T2dash`` [s], ``D`` [µm²/ms], ``B0`` [Hz], ``B1`` `(coils, x, y, z)` (the first is used) and the 4 x 4
``affine`` [mm], whose diagonal is the voxel size. Runs on CUDA.
"""

import sys
import time

import torch
from mr2.data import SpatialDimension

from mr1.model import make_voxels, tissues_from_voxels
from mr1.pdg.execute import execute
from mr1.pdg.graph import Pruning, build_plan
from mr1.pdg.lowering import lower
from mr1.seq import Sequence

p = torch.load(sys.argv[1])
zyx = lambda t: t.permute(2, 1, 0).contiguous().cuda()  # noqa: E731
maps = {'m0': zyx(p['PD']), 't1': zyx(p['T1']), 't2': zyx(p['T2']), 't2dash': zyx(p['T2dash']),
        'adc': zyx(p['D']) * 1e-9, 'b0': zyx(p['B0']), 'relative_b1': zyx(p['B1'][0])}  # fmt: skip
size = torch.diag(p['affine'][:, :3]) * torch.tensor(p['PD'].shape) * 1e-3
fov = SpatialDimension(z=float(size[2]), y=float(size[1]), x=float(size[0]))
pulses = 'shaped' if '--shaped' in sys.argv else 'instantaneous'


def tick(label: str, start: float) -> float:
    torch.cuda.synchronize()
    now = time.perf_counter()
    print(f'  {label:22s} {now - start:7.3f} s', flush=True)
    return now


t = time.perf_counter()
seq = Sequence.read(sys.argv[2])
t = tick(f'read ({len(seq)} blocks)', t)
events = lower(seq).to('cuda')
t = tick(f'lower ({len(events)} reps)', t)
voxels = make_voxels(maps, fov)
t = tick(f'voxels ({len(voxels.m0)})', t)
plan = build_plan(events, tissues_from_voxels(voxels), voxels, Pruning())
t = tick(f'prepass + plan ({plan.state_count} states)', t)
execute(plan, events, voxels, pulses=pulses)
t = tick('execute, first call', t)
execute(plan, events, voxels, pulses=pulses)
t = tick('execute, second call', t)
