"""Tests for the inspection of the magnetization at checkpoints, against the signal and against `tests.bloch`."""

import math

import pytest
import torch
from mr2.data import SpatialDimension

import mr1
from mr1.inspection import Checkpoint, Inspector, Magnetization, nearest_voxels
from mr1.model import make_voxels
from mr1.pdg import PDGInspector, Pruning, Tissue, Voxels, build_plan, execute, lower
from mr1.seq import Block, Sequence, make_adc, make_trapezoid
from tests import bloch
from tests.helper import DEVICES, SYSTEM, disk, maps, pulse
from tests.sequences import flash
from tests.test_pools import exchanging, unspoiled
from tests.test_pulses import column, point_voxels, spin_echo

FOV = SpatialDimension(5e-3, 0.2, 0.2)


def inspect_both(seq: Sequence, voxels: Voxels, checkpoints: list[Checkpoint]) -> tuple[Magnetization, Magnetization]:
    """Inspect with the PDG engine (all states) and with the isochromat reference."""
    plan = build_plan(lower(seq).to(voxels.device), [Tissue(1.0, 0.1)], pruning=Pruning.none())
    inspectors: list[Inspector] = [PDGInspector(seq, plan), bloch.BlochInspector(seq)]
    pdg, reference = (inspector(voxels, checkpoints) for inspector in inspectors)
    torch.testing.assert_close(pdg.time, reference.time, rtol=0, atol=1e-12)
    return pdg, reference


def error(magnetization: Magnetization, reference: Magnetization) -> float:
    """Largest difference of any component of the magnetization."""
    return float((magnetization.vector - reference.vector.to(magnetization.mz)).abs().max())


@pytest.mark.parametrize('device', DEVICES)
def test_signal_is_the_sum_of_the_magnetization(device: str) -> None:
    """At the ADC samples, coil · m0 · Mxy summed over the voxels is the signal, with pruning and sinc voxels."""
    seq = flash(16, fov=0.2, flip_angle=math.radians(30))
    events = lower(seq).to(device)
    voxels = make_voxels(maps(device), FOV)
    plan = build_plan(events, [Tissue(1.0, 0.1, 0.05)], voxels)
    with torch.no_grad():
        signal = execute(plan, events, voxels)
    samples = [Checkpoint.sample(i) for i in range(len(signal))]
    inspected = PDGInspector(seq, plan)(voxels, samples)
    receiver = torch.polar(torch.ones_like(events.adc_phase), events.adc_phase)[events.adc].to(signal.dtype)
    # The engine's transverse magnetization is the conjugate of that in the sense of the sequence.
    reconstructed = (inspected.mxy.conj() @ (voxels.coil * voxels.m0).T) * receiver[:, None]
    torch.testing.assert_close(reconstructed, signal, rtol=0, atol=1e-5 * float(signal.abs().max()))

    selection = torch.tensor([5, 0, 17])
    selected = PDGInspector(seq, plan)(voxels, samples[::7], selection)
    torch.testing.assert_close(selected.mxy, inspected.mxy[::7, selection.to(device)])
    torch.testing.assert_close(selected.mz, inspected.mz[::7, selection.to(device)])


def test_rf_checkpoints() -> None:
    """Before and after hard pulses: a 90° pulse of phase 0 tips Mz into +My, one of phase 90° into -Mx."""
    seq = Sequence(
        [
            Block.from_events(pulse(math.pi / 2, 1e-4)),
            Block.from_events(min_duration=1e-3),
            Block.from_events(pulse(math.pi / 2, 1e-4)),
            Block.from_events(min_duration=1e-3),
            Block.from_events(pulse(math.pi, 1e-4)),
            Block.from_events(make_adc(4, dwell=1e-5, system=SYSTEM)),
        ]
    )
    voxels = point_voxels(torch.zeros(1, 3).double(), torch.zeros(1).double(), torch.ones(1).cdouble(), 1.0, 0.1)
    checkpoints = [Checkpoint.before(0), Checkpoint.after(0), Checkpoint.after(1, 'twice'), Checkpoint.after(2)]
    pdg, reference = inspect_both(seq, voxels, checkpoints)
    assert error(pdg, reference) < 1e-3  # relaxation during the pulses
    expected = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]).double()
    torch.testing.assert_close(pdg.vector[:, 0], expected, rtol=0, atol=2e-2)  # T1 and T2 over 2 ms
    torch.testing.assert_close(pdg['twice'][0], pdg.vector[2, 0])
    torch.testing.assert_close(pdg.time, torch.tensor([-5e-5, 5e-5, 1.15e-3, 2.25e-3]).double())
    assert pdg.pulse.tolist() == [-1, 0, 1, 2]

    about_y = Sequence([Block.from_events(pulse(math.pi / 2, 1e-4, phase_offset=math.pi / 2))])
    pdg, reference = inspect_both(about_y, voxels, [Checkpoint.after(0)])
    assert error(pdg, reference) < 1e-3
    torch.testing.assert_close(pdg.vector[0, 0], torch.tensor([-1.0, 0.0, 0.0]).double(), rtol=0, atol=1e-3)


def gradient_echo(area: float = 400.0) -> Sequence:
    """Get a hard excitation, a dephaser of -``area`` along x and a readout of ``2 area``, echo in the middle."""
    dephaser = make_trapezoid('x', area=-area, duration=5e-4, rise_time=1e-4, system=SYSTEM)
    readout = make_trapezoid('x', area=2 * area, flat_time=6e-4, rise_time=1e-4, system=SYSTEM)
    adc = make_adc(7, dwell=1e-4, delay=1e-4 - 5e-5, system=SYSTEM)
    return Sequence(
        [Block.from_events(pulse(math.pi / 2, 1e-4)), Block.from_events(dephaser), Block.from_events(readout, adc)]
    )


@pytest.mark.parametrize(('t1', 't2', 'tolerance'), [(math.inf, math.inf, 1e-10), (0.5, 0.02, 3e-3)])
def test_spatial_gradient_echo(t1: float, t2: float, tolerance: float) -> None:
    """Isochromats across x dephase under the dephaser and align at the echo: the PDG matches the reference."""
    x = torch.linspace(-2e-3, 2e-3, 9, dtype=torch.float64)
    pos = torch.stack((torch.zeros_like(x), torch.zeros_like(x), x), 1)
    voxels = point_voxels(pos, torch.zeros_like(x), torch.ones_like(x, dtype=torch.complex128), t1, t2)
    checkpoints = [
        Checkpoint.after(0),
        Checkpoint.at(0, 5.5e-4, 'dephased'),
        Checkpoint.sample(3, 'echo'),
        Checkpoint.at(0, 9e-4, 'between samples'),
    ]
    pdg, reference = inspect_both(gradient_echo(), voxels, checkpoints)
    assert error(pdg, reference) < tolerance  # with relaxation: relaxation during the pulse

    dephased, echo = pdg.mxy[pdg.index('dephased')], pdg.mxy[pdg.index('echo')]
    assert dephased.abs().min() > 0.9 * echo.abs().min()  # the magnetization is there, its phase varies over x
    assert dephased.mean().abs() < 0.3 * dephased.abs().mean()
    torch.testing.assert_close(echo.angle(), torch.full_like(x, math.pi / 2), rtol=0, atol=1e-9)  # aligned, +My

    # One transverse state, read by the ADC: at the dephased point at k = -area, at the echo at k = 0.
    states = pdg.pathways_at('dephased')
    transverse = states.transverse.nonzero().flatten()
    assert len(transverse) == 1 and bool(states.measured[transverse])
    torch.testing.assert_close(states.k[transverse, 2], torch.tensor([-400.0]).double())
    torch.testing.assert_close(
        pdg.pathways_at('echo').k[transverse, 2], torch.tensor([0.0]).double(), atol=1e-9, rtol=0
    )
    torch.testing.assert_close(states.tau[transverse], torch.tensor([5.5e-4]).double())
    torch.testing.assert_close(states.contribution[transverse][0], dephased)


def test_spin_echo_refocuses_off_resonance() -> None:
    """Spread by B0 before the refocusing pulse, the isochromats align again at the spin echo."""
    tau = 2e-3
    seq = Sequence(
        [
            Block.from_events(pulse(math.pi / 2, 1e-4)),
            Block.from_events(min_duration=tau - 1e-4),
            Block.from_events(pulse(math.pi, 1e-4, phase_offset=math.pi / 2)),
            Block.from_events(min_duration=2 * tau),
        ]
    )
    b0 = torch.linspace(-100, 100, 9, dtype=torch.float64)
    voxels = point_voxels(torch.zeros(9, 3).double(), b0, torch.ones(9, dtype=torch.complex128), math.inf, math.inf)
    checkpoints = [Checkpoint.before(1), Checkpoint.at(0, 2 * tau, 'echo'), Checkpoint.at(0, 3 * tau)]
    pdg, reference = inspect_both(seq, voxels, checkpoints)
    assert error(pdg, reference) < 1e-12
    before, echo = pdg.mxy[0], pdg.mxy[1]
    assert float(before.angle().max() - before.angle().min()) > 2.0  # ± 0.2 cycles
    torch.testing.assert_close(echo, torch.full_like(echo, 1j), rtol=0, atol=1e-2)  # off-resonant pulses
    # B0 acts on the dephasing time τ: the states refocused by the 180° pulse have τ = 0 at the echo.
    states = pdg.pathways_at('echo')
    echoing = states.transverse & (states.contribution.abs().amax(1) > 0.5)
    torch.testing.assert_close(states.tau[echoing], torch.zeros(1).double(), rtol=0, atol=1e-12)


def test_slice_selective_spin_echo_matches_bloch() -> None:
    """Shaped pulses with slice selection, crushers and off-resonance: exact at every kind of checkpoint."""
    pos, b0, b1 = (x.double() if x.is_floating_point() else x.to(torch.complex128) for x in column('cpu'))
    voxels = point_voxels(pos, b0, b1, math.inf, math.inf)
    checkpoints = [
        Checkpoint.before(0),
        Checkpoint.after(0),
        Checkpoint.at(0, 1.5e-3, 'rephasing'),
        Checkpoint.sample(3),
        Checkpoint.before(1),
        Checkpoint.after(1),
        Checkpoint.sample(12),
    ]
    pdg, reference = inspect_both(spin_echo(), voxels, checkpoints)
    assert error(pdg, reference) < 1e-9
    # Right after the excitation the magnetization in the slice is tipped; outside it stays along z.
    after = pdg['after pulse 0']
    assert after[6, 2] < 0.5 and after[0, 2] > 0.99


def test_pools_with_exchange_match_bloch() -> None:
    """Longitudinal exchange within the repetitions, a non-thermal start and a selection of one pool."""
    voxels, _ = exchanging()
    seq = unspoiled(3)
    checkpoints = [Checkpoint.at(0, 2.5e-3), Checkpoint.before(1), Checkpoint.sample(5), Checkpoint.at(2, 4e-3)]
    pdg, reference = inspect_both(seq, voxels, checkpoints)
    assert error(pdg, reference) < 2e-3  # relaxation and exchange during the pulses
    plan = build_plan(lower(seq), [Tissue(1.0, 0.1)], pruning=Pruning.none())
    selection = torch.tensor([7, 2])  # the second pool and the first pool of spatial voxel 2
    selected = PDGInspector(seq, plan)(voxels, checkpoints, selection)
    torch.testing.assert_close(selected.vector, pdg.vector[:, selection])


def test_checkpoints_must_lie_between_pulses() -> None:
    """Times within an RF shape or after the sequence, and pulses or samples that do not exist, are errors."""
    seq = gradient_echo()
    plan = build_plan(lower(seq), [Tissue(1.0, 0.1)], pruning=Pruning.none())
    voxels = point_voxels(torch.zeros(1, 3), torch.zeros(1), torch.ones(1, dtype=torch.complex64), 1.0, 0.1)
    inspector = PDGInspector(seq, plan)
    for checkpoint, exception in [
        (Checkpoint.at(0, 2e-5), ValueError),
        (Checkpoint.at(0, 0.0), ValueError),
        (Checkpoint.at(0, 1.0), ValueError),
        (Checkpoint.after(1), IndexError),
        (Checkpoint.sample(7), IndexError),
    ]:
        with pytest.raises(exception):
            inspector(voxels, [checkpoint])
    assert torch.equal(inspector(voxels, [Checkpoint.at(0, -1e-3)]).mz, torch.ones(1, 1))  # before the sequence


def test_signal_model_inspects_positions_of_pools() -> None:
    """`PDGSignalModel.inspect` selects every pool at the positions and leaves the signal as it was."""
    phantom = mr1.SimPhantom.from_pools(
        {
            'water': mr1.Pool(t1=1.0, t2=0.1, initial=disk(4), m0=disk(4)),
            'fat': mr1.Pool(t1=0.3, t2=0.05, initial=0.5 * disk(4), m0=0.5 * disk(4), chemical_shift=-420.0),
        },
        SpatialDimension(5e-3, 0.02, 0.02),
    )
    seq = flash(4, fov=0.02)
    model = mr1.PDGSignalModel(seq, fov=phantom.fov, pruning=Pruning.none())
    before = model(**phantom.maps())[0]
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, -5e-3, -5e-3]])  # in the disk
    inspected = model.inspect(
        [Checkpoint.before(0), Checkpoint.after(0), Checkpoint.sample(2)], positions, **phantom.maps()
    )
    assert inspected.mz.shape == (3, 4)  # (water, fat) × positions
    torch.testing.assert_close(inspected.mz[0], torch.tensor([1.0, 1.0, 0.5, 0.5]))  # absolute magnetization
    torch.testing.assert_close(model(**phantom.maps())[0], before)
    voxels = phantom.voxels()
    torch.testing.assert_close(voxels.pos[inspected.voxel], positions.repeat(2, 1))
    assert torch.equal(inspected.voxel, nearest_voxels(voxels, positions).flatten())
