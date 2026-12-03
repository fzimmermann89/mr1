"""Tests for pools with chemical shift, exchange and hyperpolarization against the reference in `tests.bloch`."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from mr2.data import SpatialDimension

import mr1
from mr1.pdg import EventSequence, Pruning, Tissue, Voxels, build_plan, execute, graph, lower
from mr1.pdg.execute import relaxation
from mr1.pdg.loop import Loop
from mr1.pdg.pulses import pool_pulses
from mr1.seq import (
    Block,
    Sequence,
    make_adc,
    make_arbitrary_grad,
    make_arbitrary_rf,
    make_block_pulse,
    make_trapezoid,
)
from tests import bloch
from tests.helper import SYSTEM, N, disk, excitation
from tests.sequences import flash
from tests.test_pulses import SLICE, column, point_voxels, relative_error, spin_echo

SHIFT = 400.0
"""Chemical shift of the second pool [Hz]."""


def pooled(voxels: Voxels, pools: int, **per_pool: list[float] | list[list[float]]) -> Voxels:
    """Repeat point voxels for each pool, ordered `(pools, spatial voxels)`, with one receive channel each.

    ``per_pool`` sets fields from one value per pool; ``exchange`` `(pools, pools)` is the same in all voxels.
    """
    n = len(voxels)
    fields: dict[str, torch.Tensor | None] = {}
    for f in dataclasses.fields(voxels):
        value = getattr(voxels, f.name)
        if isinstance(value, torch.Tensor) and f.name not in ('nyquist', 'coil'):
            fields[f.name] = value.repeat(pools, *(1,) * (value.ndim - 1))
    for name, values in per_pool.items():
        tensor = torch.as_tensor(values, dtype=voxels.dtype, device=voxels.device)
        fields[name] = tensor[..., None].expand(*tensor.shape, n) if name == 'exchange' else tensor.repeat_interleave(n)
    coil = torch.eye(pools * n, dtype=voxels.complex_dtype, device=voxels.device)
    return dataclasses.replace(voxels, coil=coil, **fields)  # ty: ignore[invalid-argument-type]


def simulate(seq: Sequence, voxels: Voxels, pools: int, max_segment: float | None = None) -> torch.Tensor:
    """Simulate without pruning, `(adc samples, pools, spatial voxels)`."""
    events = lower(seq, max_segment).to(voxels.device)
    plan = build_plan(events, [Tissue(1.0, 0.1)], pruning=Pruning.none())
    with torch.no_grad():
        return execute(plan, events, voxels).unflatten(1, (pools, -1))


def spectral_spatial(flip_angle: float = math.radians(60)) -> Sequence:
    """Get a flyback spectral-spatial pulse as one RF event, its rephaser and a readout.

    Four slice-selective sinc sub-pulses with binomial weights, one every 1 / (2 `SHIFT`): on resonance they add
    up, at `SHIFT` consecutive sub-pulses cancel. Flyback lobes between them rewind the slice-select gradient.
    """
    period, flat, ramp, weights = 1 / (2 * SHIFT), 5e-4, 1e-4, (1.0, 3.0, 3.0, 1.0)
    amplitude = 2 / flat / SLICE  # time-bandwidth product 2
    area = amplitude * (flat + ramp)
    rewind = period - flat - 2 * ramp
    corners, values, signal = [0.0], [0.0], []
    for i, weight in enumerate(weights):
        begin = i * period
        corners += [begin + ramp, begin + ramp + flat, begin + 2 * ramp + flat]
        values += [amplitude, amplitude, 0.0]
        time = (torch.arange(round(flat / 1e-6), dtype=torch.float64) + 0.5) * 1e-6 - flat / 2
        lobe = torch.sinc(2 * time / flat) * (0.5 + 0.5 * torch.cos(2 * math.pi * time / flat))
        signal += [torch.zeros(round(ramp / 1e-6)), weight * lobe, torch.zeros(round(ramp / 1e-6))]
        if i < len(weights) - 1:
            corners += [corners[-1] + ramp, begin + period - ramp, begin + period]
            values += [-area / (rewind - ramp), -area / (rewind - ramp), 0.0]
            signal.append(torch.zeros(round(rewind / 1e-6)))
    raster = 1e-5
    centers = (torch.arange(round(corners[-1] / raster), dtype=torch.float64) + 0.5) * raster
    waveform = torch.as_tensor(np.interp(centers.numpy(), corners, values))
    gz = make_arbitrary_grad('z', waveform, first=0.0, last=0.0, dwell=raster, system=SYSTEM)
    samples = torch.cat(signal)
    rf = make_arbitrary_rf(
        samples, flip_angle, dwell=1e-6, center=len(samples) * 1e-6 / 2, use='excitation', system=SYSTEM
    )
    rephaser = make_trapezoid('z', area=-area / 2, duration=5e-4, system=SYSTEM)
    adc = make_adc(8, dwell=1e-5, system=SYSTEM)
    return Sequence([Block.from_events(rf, gz), Block.from_events(rephaser), Block.from_events(adc)])


def unspoiled(repetitions: int = 8, tr: float = 5e-3) -> Sequence:
    """Short hard pulses with an unbalanced readout gradient: echoes of earlier repetitions add to each readout."""
    blocks = []
    for r in range(repetitions):
        rf = make_block_pulse(math.radians(40), duration=1e-5, phase_offset=1.0 * r * r, system=SYSTEM)
        gradient = make_trapezoid('x', area=50.0, duration=1e-3, system=SYSTEM)
        adc = make_adc(4, dwell=1e-4, system=SYSTEM)
        blocks += [
            Block.from_events(rf),
            Block.from_events(adc),
            Block.from_events(gradient),
            Block.from_events(min_duration=tr - 1e-5 - 4e-4 - 1e-3),
        ]
    return Sequence(blocks)


def test_chemical_shift_is_an_off_resonance() -> None:
    """Without exchange, the chemical shift acts as B0: during the pulses, between them and at the readout."""
    pos, b0, b1 = column('cpu')
    pos, b0, b1 = pos.double(), b0.double(), b1.to(torch.complex128)
    reference = bloch.simulate_pools(spin_echo(), pos, b0, b1, [0.0, 170.0], [math.inf] * 2, [math.inf] * 2)
    voxels = pooled(point_voxels(pos, b0, b1, math.inf, math.inf), 2, shift=[0.0, 170.0])
    assert relative_error(simulate(spin_echo(), voxels, 2), reference) < 1e-10
    assert relative_error(simulate(spin_echo(), voxels, 2, max_segment=5e-4), reference) < 1e-10


def test_spectral_spatial_pulse() -> None:
    """A spectral-spatial pulse excites the slice of the pool on resonance and not the pool at its stop band."""
    z = torch.linspace(-1.2 * SLICE, 1.2 * SLICE, 13, dtype=torch.float64)
    pos = torch.stack((z, torch.zeros_like(z), torch.zeros_like(z)), 1)
    b0, b1 = torch.linspace(-5, 5, len(z), dtype=torch.float64), torch.ones(len(z), dtype=torch.complex128)
    seq = spectral_spatial()
    reference = bloch.simulate_pools(seq, pos, b0, b1, [0.0, SHIFT], [math.inf] * 2, [math.inf] * 2)
    signal = simulate(seq, pooled(point_voxels(pos, b0, b1, math.inf, math.inf), 2, shift=[0.0, SHIFT]), 2)
    assert relative_error(signal, reference) < 1e-9
    center = signal[0, :, len(z) // 2].abs()
    assert center[0] > 0.8 and center[1] < 0.02  # sin(60°) in the slice, the stop band elsewhere
    assert signal[0, 0, 0].abs() < 0.05  # outside the slice


SHIFTS = [0.0, 330.0]  # not a multiple of 1 / TR: the phase of stored magnetization matters
T1, T2 = [0.05, 0.03], [0.03, 0.02]
EXCHANGE = [[3.0, 8.0], [40.0, 0.0]]  # 40 / s from the first to the second pool, 3 / s lost
INITIAL, EQUILIBRIUM = [1.0, 0.1], [0.2, 0.05]


def exchanging(shift: list[float] = SHIFTS) -> tuple[Voxels, dict]:
    """Hyperpolarized, exchanging pools at positions along the readout, and the arguments of the reference."""
    x = torch.linspace(-4e-3, 4e-3, 5, dtype=torch.float64)
    pos = torch.stack((torch.zeros_like(x), torch.zeros_like(x), x), 1)
    b0, b1 = torch.linspace(-20, 20, len(x), dtype=torch.float64), torch.ones(len(x), dtype=torch.complex128)
    voxels = pooled(
        point_voxels(pos, b0, b1, 1.0, 1.0),
        2,
        r1=[1 / t for t in T1],
        r2=[1 / t for t in T2],
        shift=shift,
        exchange=EXCHANGE,
        initial=INITIAL,
        equilibrium=EQUILIBRIUM,
    )
    reference = {
        'pos': pos,
        'b0': b0,
        'b1': b1,
        'shift': shift,
        't1': T1,
        't2': T2,
        'exchange': torch.tensor(EXCHANGE),
        'initial': INITIAL,
        'equilibrium': EQUILIBRIUM,
    }
    return voxels, reference


def test_exchange_matches_bloch_mcconnell() -> None:
    """Longitudinal exchange in an unspoiled sequence, with regrowth, loss and a non-thermal start."""
    voxels, arguments = exchanging()
    signal = simulate(unspoiled(), voxels, 2)
    slow_exchange = bloch.simulate_pools(unspoiled(), **arguments, transverse_exchange=False)
    assert relative_error(signal, slow_exchange) < 1e-3  # relaxation and exchange during the pulses
    # Transverse magnetization that transfers between the pools averages out: about rate / shift difference
    assert relative_error(signal, bloch.simulate_pools(unspoiled(), **arguments)) < 5e-2
    isolated = simulate(unspoiled(), dataclasses.replace(voxels, exchange=None), 2)
    assert relative_error(isolated, slow_exchange) > 0.1


def test_pools_of_one_shift_keep_their_transverse_magnetization() -> None:
    """Between pools of the same chemical shift, e.g. compartments, exchange does not dephase."""
    voxels, arguments = exchanging(shift=[0.0, 0.0])
    r2 = relaxation(voxels, torch.tensor([1e-3, 1e-3])).rates[2]
    torch.testing.assert_close(r2.unflatten(0, (2, -1))[:, 0], torch.tensor([1 / 0.03 + 3.0, 1 / 0.02]).double())
    signal = simulate(unspoiled(), voxels, 2).sum(1)  # the pools are not separable: compare their sum
    assert relative_error(signal, bloch.simulate_pools(unspoiled(), **arguments).sum(1)) < 5e-2


def test_exchange_gradients_match_finite_differences() -> None:
    """The adjoints of the loop and the readout with exchange, regrowth and chemical shift."""
    voxels, _ = exchanging()
    events = lower(unspoiled(4))
    plan = build_plan(events, [Tissue(1.0, 0.1)], pruning=Pruning.none())
    names = ('exchange', 'shift', 'initial', 'equilibrium', 'r1', 'r2', 'b0')
    values = [getattr(voxels, name).clone() for name in names]

    def loss(*leaves: torch.Tensor) -> torch.Tensor:
        signal = execute(plan, events, dataclasses.replace(voxels, **dict(zip(names, leaves, strict=True))))
        return (signal.real + 0.6 * signal.imag).square().sum()

    gradients = torch.autograd.grad(loss(*(value.requires_grad_() for value in values)), values)
    generator = torch.Generator().manual_seed(0)
    for i, (name, gradient) in enumerate(zip(names, gradients, strict=True)):
        direction = torch.randn(values[i].shape, generator=generator, dtype=torch.float64)
        step = 1e-6 * float(values[i].detach().abs().max()) * direction
        with torch.no_grad():
            up = loss(*values[:i], values[i] + step, *values[i + 1 :])
            down = loss(*values[:i], values[i] - step, *values[i + 1 :])
        expected, got = float(up - down) / 2, float((gradient * step).sum())
        assert expected != 0, name
        assert abs(got - expected) < 1e-5 * abs(expected), (name, got, expected)


def test_phantom_of_pools() -> None:
    """Pools on the phantom: the product pool is kept, and without exchange the pools are independent."""
    substrate = disk()
    pools = {
        'substrate': mr1.Pool(initial=substrate, t1=1.0, t2=0.1),
        'product': mr1.Pool(t1=0.8, t2=0.08, chemical_shift=50.0),
    }
    fov = SpatialDimension(5e-3, 0.2, 0.2)
    coupled = mr1.SimPhantom.from_pools(pools, fov, exchange={('substrate', 'product'): 2.0})
    voxels = coupled.voxels()
    assert len(voxels) == 2 * int(substrate.sum()) and voxels.exchange is not None
    assert voxels.exchange.shape == (2, 2, int(substrate.sum())) and voxels.exchange[1, 0, 0] == 2.0
    assert voxels.equilibrium is not None
    torch.testing.assert_close(voxels.equilibrium, torch.zeros(len(voxels)))
    seq = flash(N)
    with_exchange = mr1.simulate(seq, coupled, pruning=Pruning.none()).data
    isolated = mr1.simulate(seq, mr1.SimPhantom.from_pools(pools, fov), pruning=Pruning.none()).data
    single = mr1.SimPhantom.from_pools({'substrate': pools['substrate']}, fov)
    alone = mr1.simulate(seq, single, pruning=Pruning.none()).data
    torch.testing.assert_close(isolated, alone)  # a pool without magnetization gives no signal
    assert (with_exchange - isolated).abs().max() > 1e-2 * isolated.abs().max()
    with pytest.raises(ValueError, match='real'):
        dataclasses.replace(coupled, m0=coupled.m0 * 1j).voxels()
    maps = coupled.maps() | {'exchange': torch.zeros(2, 2, 1)}
    with pytest.raises(ValueError, match='Exchange needs'):
        mr1.model.make_voxels(maps, fov)


def test_loop_needs_exchange_and_its_index_together() -> None:
    voxels, _ = exchanging()
    events = lower(unspoiled(2))
    plan = build_plan(events, [Tissue(1.0, 0.1)], pruning=Pruning.none())
    relax = relaxation(voxels, torch.tensor([5e-3, 5e-3], dtype=torch.float64))
    zeros = torch.zeros(len(voxels), dtype=torch.float64)
    coefficients = torch.zeros(2, 6, len(voxels), dtype=torch.float64)
    exponents = torch.zeros(plan.state_count, 3, dtype=torch.float64)
    arguments = (plan, zeros, zeros, coefficients, coefficients, exponents, relax.rates, relax.regrowth)
    with pytest.raises(ValueError, match='together'):
        Loop.apply(*arguments, relax.exchange, None)
    with pytest.raises(ValueError, match='one entry per repetition'):
        Loop.apply(*arguments, relax.exchange, (0,))


def test_prepass_uses_the_pulses_as_each_pool_sees_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pool in the stop band of a spectral-spatial pulse is barely rotated, also if it is the only pool."""
    z = torch.linspace(-1.2 * SLICE, 1.2 * SLICE, 13, dtype=torch.float64)
    pos = torch.stack((z, torch.zeros_like(z), torch.zeros_like(z)), 1)
    voxels = point_voxels(pos, torch.zeros_like(z), torch.ones(len(z), dtype=torch.complex128), 1.0, 0.1)
    events = lower(spectral_spatial())
    assert pool_pulses(events, voxels) is None
    both = pool_pulses(events, pooled(voxels, 2, shift=[0.0, SHIFT]))
    assert both is not None and both[0].shape == (2, 1)
    assert abs(float(both[0][0, 0]) - math.radians(60)) < 0.02 and float(both[0][1, 0]) < 0.03
    stop_band = dataclasses.replace(voxels, shift=torch.full_like(z, SHIFT))
    alone = pool_pulses(events, stop_band)
    assert alone is not None
    torch.testing.assert_close(alone[0][0], both[0][1])
    # the prepass uses them unless the simulation rotates by the nominal flip angles
    used = []
    monkeypatch.setattr(graph, 'pool_pulses', lambda *arguments: used.append(arguments))
    build_plan(events, [Tissue(1.0, 0.1)], stop_band, pulses='instantaneous')
    assert not used
    build_plan(events, [Tissue(1.0, 0.1)], stop_band)
    assert len(used) == 1


def test_merge_tolerance_merges_noise_and_keeps_real_steps() -> None:
    """Gradient moments that repeat only up to rounding give one state, while real steps of a repetition stay apart."""
    x = torch.linspace(-4e-3, 4e-3, 5, dtype=torch.float64)
    pos = torch.stack((torch.zeros_like(x), torch.zeros_like(x), x), 1)
    voxels = point_voxels(pos, 10 * torch.ones(5, dtype=torch.float64), torch.ones(5, dtype=torch.complex128), 1.0, 0.5)
    merging = Pruning(0.0, 0.0, None, 0.0, merge_tolerance=1e-3)

    def sequence(areas: list[float]) -> EventSequence:
        blocks = []
        for area in areas:
            rf = make_block_pulse(math.radians(30), duration=1e-5, system=SYSTEM)
            gradient = make_trapezoid('x', area=area, duration=1e-3, system=SYSTEM)
            weak = make_trapezoid('x', area=0.05, duration=4e-4, system=SYSTEM)  # small steps between the samples
            adc = make_adc(2, dwell=1e-4, system=SYSTEM)
            blocks += [Block.from_events(rf), Block.from_events(adc, weak), Block.from_events(gradient)]
        return lower(Sequence(blocks))

    def run(events: EventSequence, pruning: Pruning) -> tuple[torch.Tensor, int]:
        plan = build_plan(events, [Tissue(1.0, 0.5)], voxels, pruning)
        with torch.no_grad():
            return execute(plan, events, voxels), plan.state_count

    exact = sequence([50.0] * 8)
    noisy = sequence([50.0 + 2e-2 * math.sin(7.0 * r) for r in range(8)])  # 8e-5 cycles across the voxels
    reference, states = run(exact, Pruning.none())
    assert run(exact, merging)[1] == states  # 50 / m is a real step: nothing merges
    torch.testing.assert_close(run(exact, merging)[0], reference)
    signal, merged = run(noisy, merging)
    unmerged, separate = run(noisy, Pruning.none())
    assert states <= merged < 1.2 * states < separate  # noise that adds up can still cross a cell border
    assert relative_error(signal, unmerged) < 1e-3
    # a short repetition against a coarse tolerance: the grid follows the repetition, not the tolerance
    short = lower(
        Sequence(
            [
                block
                for _ in range(12)
                for block in (
                    excitation(),
                    Block.from_events(make_adc(2, dwell=1e-4, system=SYSTEM)),
                    Block.from_events(min_duration=4e-3),
                )
            ]
        )
    )
    coarse = Pruning(0.0, 0.0, None, 0.0, merge_tolerance=0.1)
    torch.testing.assert_close(run(short, coarse)[0], run(short, Pruning.none())[0])
    with pytest.raises(ValueError, match='positive'):
        build_plan(exact, [Tissue(1.0, 0.5)], voxels, Pruning(merge_tolerance=0.0))
    with pytest.raises(ValueError, match='needs the voxels'):
        build_plan(exact, [Tissue(1.0, 0.5)], pruning=merging)


def test_exchange_with_a_single_pulse_and_slice_samples() -> None:
    """A sequence of one repetition has no propagator; the positions within a voxel share its magnetization."""
    seq = Sequence([excitation(), Block(adc=make_adc(2, dwell=1e-4, system=SYSTEM))])
    pools = {'substrate': mr1.Pool(initial=torch.ones(1, 1, 1), t1=1.0, t2=10.0), 'product': mr1.Pool(t1=1.0, t2=10.0)}
    phantom = mr1.SimPhantom.from_pools(
        pools, SpatialDimension(5e-3, 0.2, 0.2), exchange={('substrate', 'product'): 2.0}
    )
    signal = mr1.simulate(seq, phantom).data.flatten()
    assert float(signal[0].abs()) == pytest.approx(1.0, abs=1e-3)
    torch.testing.assert_close(mr1.simulate(seq, phantom, slice_samples=4).data.flatten(), signal, rtol=1e-5, atol=0)
