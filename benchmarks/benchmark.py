"""Time the main pass: forward, and forward + backward with respect to T2.

Usage: python benchmarks/benchmark.py [--device cuda|cpu] [--size N] [--sequences flash bssfp tse epi]
                                      [--repeats R] [--threads T] [--coils C] [--pulses shaped]

The phantom is a disk (63 % of the n × n grid) with smooth random T1, T2, T2', ADC, B0 and B1 maps.
Sequences are those of `benchmarks/sequences.py`, by default with instantaneous pulses, one receive coil and
the default pruning. Timed is `mr1.pdg.execute` on a fixed plan (median of the repeats, after warm-up calls that
compile the kernels and capture the CUDA graphs); the backward pass differentiates ``|signal|²`` with
respect to the T2 of every voxel.
"""

import argparse
import statistics
import time

import torch
from mr2.data import SpatialDimension
from sequences import bssfp, epi, flash, tse

from mr1 import SimPhantom
from mr1.model import tissues_from_voxels
from mr1.pdg import Pruning, Voxels, build_plan, execute, lower

BUILDERS = {'flash': flash, 'bssfp': bssfp, 'tse': tse, 'epi': epi}
TARGETS = {  # forward, forward + backward [ms]
    ('cuda', 128): {'flash': (15, 45), 'bssfp': (200, 700), 'tse': (10, 30), 'epi': (6, 10)},
    ('cpu', 64): {'flash': (50, 150)},
}


def phantom(n: int) -> SimPhantom:
    """Disk with smooth random maps, as the phantom of the regression fixtures."""
    generator = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
    smooth = lambda scale: 1 + scale * torch.rand(1, n, n, generator=generator)  # noqa: E731
    return SimPhantom(
        m0=((yy**2 + xx**2) < 0.8).float()[None] * smooth(0.5),
        t1=0.8 * smooth(1.0),
        t2=0.06 * smooth(1.0),
        t2dash=0.03 * smooth(1.0),
        adc=1e-9 * smooth(2.0),
        b0=10 * (xx + 0.3 * yy)[None],
        relative_b1=(0.9 + 0.2 * yy)[None],
        fov=SpatialDimension(0.005, 0.2, 0.2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--size', type=int, default=None, help='matrix size (default: 128 on CUDA, 64 on the CPU)')
    parser.add_argument('--sequences', nargs='+', default=list(BUILDERS), choices=list(BUILDERS))
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--threads', type=int, default=32, help='CPU threads')
    parser.add_argument('--coils', type=int, default=1, help='receive coils (random smooth sensitivities)')
    parser.add_argument('--pulses', default='instantaneous', choices=['instantaneous', 'shaped'])
    args = parser.parse_args()
    device = args.device
    n = args.size or (128 if device == 'cuda' else 64)
    torch.set_num_threads(args.threads)

    def clock() -> float:
        if device == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter()

    generator = torch.Generator().manual_seed(1)
    coil = torch.polar(1 + torch.rand(args.coils, 1, n, n, generator=generator), torch.rand(args.coils, 1, 1, 1))
    voxels = phantom(n).to(device).voxels(coil.to(device) if args.coils > 1 else None)
    setup = f'{len(voxels)} voxels, {args.coils} coil(s), {args.pulses} pulses, torch {torch.__version__}'
    print(f'{device}, {n} x {n}, {setup}')
    header = ('sequence', 'repetitions', 'states', 'measured', 'pairs', 'plan [s]', 'forward [ms]')
    header += ('+ backward [ms]', 'target')
    print('| ' + ' | '.join(header) + ' |')
    print('|' + ' --- |' * len(header))
    for name in args.sequences:
        events = lower(BUILDERS[name](n)).to(device)
        start = clock()
        plan = build_plan(events, tissues_from_voxels(voxels), voxels, Pruning())
        plan_time = clock() - start
        t2 = (1 / voxels.r2).requires_grad_()

        def forward(plan=plan, events=events) -> None:  # noqa: ANN001
            with torch.no_grad():
                execute(plan, events, voxels, pulses=args.pulses)

        def both(plan=plan, events=events, t2=t2) -> None:  # noqa: ANN001
            fields = {f: getattr(voxels, f) for f in voxels.__dataclass_fields__}
            signal = execute(plan, events, Voxels(**(fields | {'r2': 1 / t2})), pulses=args.pulses)
            torch.autograd.grad(signal.abs().square().sum(), t2)

        times = []
        for run in (forward, both):
            for _ in range(3):
                run()
            samples = []
            for _ in range(args.repeats):
                start = clock()
                run()
                samples.append(clock() - start)
            times.append(1e3 * statistics.median(samples))
        target = TARGETS.get((device, n), {}).get(name)
        cells = (name, len(events), plan.state_count, plan.measured_count, len(plan.pair_row), f'{plan_time:.2f}')
        cells += (f'{times[0]:.1f}', f'{times[1]:.1f}', f'{target[0]} / {target[1]}' if target else '-')
        print('| ' + ' | '.join(str(cell) for cell in cells) + ' |', flush=True)


if __name__ == '__main__':
    main()
