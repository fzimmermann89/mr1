"""Tests for through-plane flow: moving spins against the isochromat reference, and inflow of fresh spins."""

import dataclasses
import math
from collections.abc import Callable

import numpy as np
import pytest
import torch
from mr2.data import SpatialDimension

import mr1
from mr1.model import ThroughPlaneFlow, flow_voxels, grid_receive, make_voxels
from mr1.pdg import Pruning, Tissue, build_plan, execute, lower
from mr1.pdg.data import Voxels
from mr1.pdg.execute import adc_times
from mr1.seq import Block, Sequence, make_adc, make_block_pulse, make_sinc_pulse, make_trapezoid
from tests import bloch
from tests.helper import DEVICES, SYSTEM
from tests.test_pulses import SLICE, point_voxels, relative_error, spin_echo

RAMP = 1e-4
"""Gradient ramp time [s]."""
WINDOW = 0.064
"""Thickness of the window of the inflow phantom along z [m]."""


def moving_column(velocity: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions along z from upstream of the slice into it, at the center of the first pulse, and velocities."""
    z = torch.linspace(-2.5 * SLICE, 1.2 * SLICE, 19, dtype=torch.float64)
    pos = torch.stack((z, 0.1 * z, -0.2 * z), 1)
    return pos, torch.tensor((velocity, 0.03, -0.05), dtype=torch.float64).expand_as(pos)


def ramped_spin_echo() -> Sequence:
    """Get the spin echo with an excitation played during the ramps of its slice-selection gradient."""
    seq = spin_echo()
    rf, gz = seq.blocks[0].rf, seq.blocks[0].gz
    ramp = make_trapezoid(
        'z', amplitude=gz.amplitude, rise_time=0.8e-3, flat_time=0.4e-3, delay=rf.delay, system=SYSTEM
    )
    rephaser = make_trapezoid('z', area=-ramp.area / 2, duration=1e-3, system=SYSTEM)
    return Sequence([Block.from_events(rf, ramp), Block.from_events(rephaser), *seq.blocks[2:]])


@pytest.mark.parametrize(
    ('sequence', 'max_segment', 'velocity'),
    [(spin_echo, None, 0.5), (spin_echo, None, 2.0), (ramped_spin_echo, None, 2.0), (spin_echo, 5e-4, 2.0)],
    ids=['slow', 'fast', 'gradient ramps during the pulse', 'segmented pulses'],
)
def test_moving_spins_match_bloch(sequence: Callable[[], Sequence], max_segment: float | None, velocity: float) -> None:
    """Spins excited in one place and refocused in another (6 mm in 3 ms at 2 m/s), with relaxation-free echoes.

    Pulses act where the spins are during the pulse, and the gradients encode their path: exact up to the time step
    of the reference, also with gradients that change during a pulse and with pulses split into segments.
    """
    pos, speed = moving_column(velocity)
    b0, b1 = torch.zeros(len(pos), dtype=torch.float64), torch.full((len(pos),), 0.9 + 0.1j, dtype=torch.complex128)
    reference = bloch.simulate(sequence(), pos, b0, b1, math.inf, math.inf, velocity=speed)
    events = lower(sequence(), max_segment)
    plan = build_plan(events, [Tissue(math.inf, math.inf)], pruning=Pruning.none())
    voxels = point_voxels(pos, b0, b1, math.inf, math.inf)
    with torch.no_grad():
        moving = execute(plan, events, voxels, voxel_motion=lambda t: pos + speed * t[:, None, None])
        static = execute(plan, events, voxels)
    assert relative_error(moving, reference) < 1e-6
    assert relative_error(static, reference) > 0.1


@pytest.mark.parametrize('device', DEVICES)
def test_receive_sensitivity_follows_the_spins(device: str) -> None:
    """Two coils whose sensitivity varies along z receive the spins where they are at every ADC sample."""
    pos, speed = moving_column(1.0)
    b0, b1 = torch.zeros(len(pos), dtype=torch.float64), torch.ones(len(pos), dtype=torch.complex128)
    reference = bloch.simulate(spin_echo(), pos, b0, b1, math.inf, math.inf, velocity=speed)

    def receive(positions: torch.Tensor) -> torch.Tensor:
        z = positions[..., 0]
        return torch.stack((torch.complex(1 + 40 * z, 0 * z), torch.polar(torch.ones_like(z), 300 * z)))

    events = lower(spin_echo()).to(device)
    plan = build_plan(events, [Tissue(math.inf, math.inf)], pruning=Pruning.none())
    voxels = point_voxels(pos.to(device), b0.to(device), b1.to(device), math.inf, math.inf)
    voxels = dataclasses.replace(voxels, coil=torch.ones((1, len(pos)), dtype=torch.complex128, device=device))
    motion = lambda t: voxels.pos + speed.to(device) * t[:, None, None]
    with torch.no_grad():
        signal = execute(plan, events, voxels, voxel_motion=motion, receive=receive)
    at_samples = motion(adc_times(plan, events)).cpu()
    expected = (receive(at_samples) * reference).sum(-1).T
    torch.testing.assert_close(signal.cpu(), expected, rtol=0, atol=1e-6 * float(expected.abs().max()))
    with pytest.raises(ValueError, match='needs voxel_motion'):
        execute(plan, events, voxels, receive=receive)


def test_grid_receive_interpolates_between_voxel_centers() -> None:
    csm = (
        torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.complex128)[None, :, None, None]
        * torch.tensor([1, 1j])[:, None, None, None]
    )  # (coils, z, y, x)
    receive = grid_receive(csm, SpatialDimension(0.04, 0.01, 0.01))  # voxel centers at z = -20, -10, 0, 10 mm
    z = torch.tensor([-0.02, -0.015, 0.0, 0.01, 0.03, -0.05], dtype=torch.float64)
    pos = torch.stack((z, torch.full_like(z, 0.003), torch.full_like(z, -0.004)), -1)
    expected = torch.tensor([1.0, 1.5, 4.0, 8.0, 8.0, 1.0], dtype=torch.complex128)
    torch.testing.assert_close(receive(pos), torch.stack((expected, 1j * expected)))
    assert receive(pos.reshape(2, 3, 3)).shape == (2, 2, 3)


def in_order(voxels: Voxels) -> torch.Tensor:
    """Order of the packets by component and position (z, y, x)."""
    pos = voxels.pos.detach().cpu().double().numpy().round(6)  # [µm]: float32 positions
    component = np.zeros(len(pos)) if voxels.component is None else voxels.component.cpu().numpy()
    return torch.as_tensor(np.lexsort((pos[:, 2], pos[:, 1], pos[:, 0], component)), device=voxels.pos.device)


@pytest.mark.parametrize('nz', [4, 5])
def test_static_packets_are_those_of_make_voxels(nz: int) -> None:
    fov, samples = SpatialDimension(0.002 * nz, 0.002, 0.004), 4
    maps = {'m0': torch.rand(2, nz, 1, 2) + 0.1, 't1': torch.linspace(1, 2, nz)[:, None, None], 't2': torch.tensor(0.1)}
    static = flow_voxels(maps, fov, ThroughPlaneFlow(0.0), 0.1, samples=samples)
    expected = make_voxels(maps, fov, slice_samples=samples)
    assert static.window == pytest.approx(((-(nz // 2) - 0.5) * 0.002, (nz - nz // 2 - 0.5) * 0.002))
    ours, theirs = in_order(static.voxels), in_order(expected)
    for name in ('pos', 'm0', 'r1', 'component'):
        torch.testing.assert_close(getattr(static.voxels, name)[ours], getattr(expected, name)[theirs])
    torch.testing.assert_close(static.voxels.nyquist, expected.nyquist)


@pytest.mark.parametrize('velocity', [0.1, -0.1])
def test_packets_cover_the_window_and_the_inflow(velocity: float) -> None:
    """Flowing columns extend upstream by what flows in, with the properties of the upstream edge voxel."""
    fov, samples, duration = SpatialDimension(0.008, 0.002, 0.002), 4, 0.1
    t1 = torch.tensor([1.0, 1.1, 1.2, 1.3])[:, None, None]  # (z, y, x), 2 mm voxels
    maps = {'m0': torch.ones(4, 1, 2), 't1': t1, 't2': torch.tensor(0.1)}
    # One column flows at 0.1 m/s (10 mm in the sequence: 5 voxels upstream), the other stays.
    flowing = flow_voxels(maps, fov, ThroughPlaneFlow(torch.tensor([[velocity, 0.0]])), duration, samples=samples)
    lo, hi = flowing.window
    x = flowing.voxels.pos[:, 2]
    moving = x < 0
    assert int(moving.sum()) == (4 + 5) * samples and int((~moving).sum()) == 4 * samples
    z = flowing.voxels.pos[:, 0]
    upstream = z < lo if velocity > 0 else z > hi
    assert int(upstream.sum()) == 5 * samples
    edge = 1 / 1.0 if velocity > 0 else 1 / 1.3
    torch.testing.assert_close(flowing.voxels.r1[upstream], torch.full((5 * samples,), edge))
    later = flowing.motion(torch.tensor([0.0, duration]))
    torch.testing.assert_close(later[1, :, 0] - later[0, :, 0], torch.where(moving, velocity * duration, 0.0))
    end = later[1, moving, 0]
    assert (end.min() >= lo - 1e-12) if velocity > 0 else (end.max() <= hi + 1e-12)  # every packet reaches the window


@pytest.mark.parametrize('device', DEVICES)
def test_flow_voxels_thresholds_tissues_and_devices(device: str) -> None:
    """Packets of tissues on any device.

    Background below the threshold may have no relaxation times; tissues keep their component; scalar maps may stay
    on the CPU; coil sensitivities without z are static.
    """
    fov = SpatialDimension(0.004, 0.002, 0.004)
    m0 = torch.tensor([[[1.0, 1e-8], [1.0, 1.0]], [[0.5, 0.0], [0.0, 0.5]]], device=device)[:, :, None]  # (2, z, 1, x)
    t1 = torch.where(m0 > 1e-6, 1.0, 0.0)
    maps = {'m0': m0, 't1': t1, 't2': torch.tensor(0.1)}
    csm = torch.tensor([1.0, 2.0j], device=device)[:, None, None, None].expand(2, 1, 1, 2).to(torch.complex64)
    packets = flow_voxels(maps, fov, ThroughPlaneFlow(torch.tensor(0.01)), 0.1, csm, samples=2)
    voxels = packets.voxels
    assert packets.receive is None
    assert voxels.pos.device.type == torch.device(device).type
    # Half a voxel upstream: one more row; per tissue and column, the voxels with m0 among them.
    assert len(voxels) == 2 * (3 + 1 + 2 + 1)
    assert set(voxels.component.tolist()) == {0, 1}
    expected = torch.tensor([1.0, 2.0j], dtype=torch.complex64)[:, None].expand(2, len(voxels))
    torch.testing.assert_close(voxels.coil.cpu(), expected)
    with pytest.raises(ValueError, match='scalar or a map'):
        flow_voxels(maps, fov, ThroughPlaneFlow(torch.zeros(2)), 0.1)
    with pytest.raises(ValueError, match='exchange'):
        flow_voxels(maps | {'exchange': torch.zeros(2, 2)}, fov, ThroughPlaneFlow(0.0), 0.1)


def saturation_profile(saturations: int = 8, tr: float = 10e-3, n: int = 64) -> Sequence:
    """Slice-selective saturation at z = 0 every ``tr``, then a hard 90° pulse and a readout along z.

    The readout covers twice the window, so that spins that flowed out of the window are not aliased.
    """
    shape = {'duration': 2e-3, 'slice_thickness': SLICE, 'time_bw_product': 4, 'apodization': 0.5, 'system': SYSTEM}
    rf, gz, _ = make_sinc_pulse(math.pi / 2, return_gz=True, use='excitation', **shape)
    crusher = make_trapezoid('z', area=8 / SLICE, flat_time=2e-3, rise_time=RAMP, system=SYSTEM)
    blocks = []
    for _ in range(saturations):
        blocks += [Block.from_events(rf, gz), Block.from_events(crusher), Block.from_events(min_duration=tr - 4.2e-3)]
    readout_fov, dwell = 2 * WINDOW, 1e-5
    amplitude = 1 / (readout_fov * dwell)
    prephaser = make_trapezoid(
        'z', area=-(n / 2 + 0.5) / readout_fov - amplitude * RAMP / 2, flat_time=5e-4, rise_time=RAMP, system=SYSTEM
    )
    readout = make_trapezoid(
        'z', area=n / readout_fov + amplitude * RAMP, flat_time=n * dwell, rise_time=RAMP, system=SYSTEM
    )
    blocks += [
        Block.from_events(make_block_pulse(math.pi / 2, duration=1e-4, system=SYSTEM, use='excitation')),
        Block.from_events(prephaser),
        Block.from_events(readout, make_adc(n, dwell=dwell, delay=RAMP, system=SYSTEM)),
    ]
    return Sequence(blocks, definitions={'FOV': [0.01, 0.01, readout_fov]})


def profile(velocity: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the positions [m] and the magnitude of the projection along z of a column flowing with ``velocity``."""
    seq = saturation_profile()
    model = mr1.PDGSignalModel(
        seq, fov=SpatialDimension(WINDOW, 0.01, 0.01), slice_samples=8, flow=ThroughPlaneFlow(velocity)
    )
    signal = model(torch.ones(64, 1, 1), torch.tensor(1.2), torch.tensor(0.2))[0].reshape(-1)
    projection = torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(signal))).abs()
    z = (torch.arange(len(signal)) - len(signal) // 2) * (2 * WINDOW / len(signal))
    return z, projection


def test_upstream_spins_are_fresh_and_downstream_spins_saturated() -> None:
    """A spatially encoded inflow experiment: the saturated band flows downstream, fresh spins flow in.

    Saturation pulses at 0, 10, ..., 70 ms, the readout at about 81 ms. At 0.2 m/s, spins that were in the slice
    at a saturation are, at the readout, in a band from 2 mm (last pulse) to 16 mm (first pulse) downstream of it.
    """
    z, still = profile(0.0)
    fresh = still[(z.abs() > 0.008) & (z.abs() < 0.025)].mean()

    def level(along: torch.Tensor, projection: torch.Tensor, lo: float, hi: float) -> float:
        """Mean of the projection from ``lo`` to ``hi`` along the flow, relative to fresh spins."""
        return float(projection[(along >= lo) & (along <= hi)].mean() / fresh)

    assert level(z, still, -0.002, 0.002) < 0.5  # static: only the slice is saturated
    assert level(z, still, 0.004, 0.014) == pytest.approx(1.0, abs=0.03)
    for velocity in (0.2, -0.2):
        z, flowing = profile(velocity)
        along = z * math.copysign(1.0, velocity)
        assert level(along, flowing, -0.026, -0.006) == pytest.approx(1.0, abs=0.04)  # upstream: fresh
        # The saturated band, downstream. Crossing the slice, a spin is flipped 2 or 3 times at different points of
        # the slice profile, so it is not fully saturated.
        assert level(along, flowing, 0.004, 0.014) < 0.3
        assert level(along, flowing, 0.024, 0.04) == pytest.approx(1.0, abs=0.04)  # beyond it: never saturated


def test_flow_without_velocity_matches_static_slices() -> None:
    seq = saturation_profile(saturations=2, n=16)
    fov = SpatialDimension(WINDOW, 0.01, 0.01)
    maps = (torch.ones(8, 1, 1), torch.tensor(1.2), torch.tensor(0.2))
    static = mr1.PDGSignalModel(seq, fov=fov, slice_samples=4)(*maps)[0]
    flowing = mr1.PDGSignalModel(seq, fov=fov, slice_samples=4, flow=ThroughPlaneFlow(0.0))(*maps)[0]
    torch.testing.assert_close(flowing, static, rtol=1e-4, atol=1e-5 * float(static.abs().max()))


def test_velocity_gradient_matches_finite_differences() -> None:
    """Through the slice-selective pulses, the flow phase and the receive sensitivity along the path."""
    seq = saturation_profile(saturations=2, tr=6e-3, n=16)
    fov = SpatialDimension(WINDOW, 0.01, 0.01)
    maps = (torch.ones(8, 1, 1, dtype=torch.float64), torch.tensor(1.2).double(), torch.tensor(0.2).double())
    csm = torch.linspace(0.5, 1.5, 8, dtype=torch.float64)[None, :, None, None].to(torch.complex128)
    plan_model = mr1.PDGSignalModel(seq, csm, fov=fov, slice_samples=4, flow=ThroughPlaneFlow(0.3))
    plan_model(*maps)

    def loss(velocity: torch.Tensor) -> torch.Tensor:
        plan_model.flow = ThroughPlaneFlow(velocity)
        signal = plan_model(*maps)[0]
        return (signal.real + 0.4 * signal.imag).square().sum()

    velocity = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(loss(velocity), velocity)
    step = 1e-6
    with torch.no_grad():
        difference = (loss(velocity + step) - loss(velocity - step)) / (2 * step)
    assert gradient.abs() > 0
    torch.testing.assert_close(gradient, difference, rtol=1e-5, atol=0)


def test_packet_positions_are_exact_across_the_map() -> None:
    """Every column of a large stationary map has the same packets along z, in float32."""
    maps = {'m0': torch.ones(1, 256, 256), 't1': torch.tensor(1.0), 't2': torch.tensor(0.1)}
    packets = flow_voxels(maps, SpatialDimension(0.01, 0.256, 0.256), ThroughPlaneFlow(0.0), 0.1, samples=2)
    assert packets.voxels.dtype == torch.float32
    assert sorted(set(packets.voxels.pos[:, 0].tolist())) == pytest.approx([-0.0025, 0.0025], rel=1e-6)


def test_flow_without_magnetization_has_no_signal() -> None:
    seq = saturation_profile(saturations=1, n=16)
    model = mr1.PDGSignalModel(seq, fov=SpatialDimension(WINDOW, 0.01, 0.01), flow=ThroughPlaneFlow(0.1))
    (signal,) = model(torch.zeros(4, 1, 1), torch.tensor(1.2), torch.tensor(0.2))
    assert signal.shape[-1] == 16
    assert torch.all(signal == 0)
