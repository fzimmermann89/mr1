"""Tests for importing and exporting Pulseq sequences with pypulseq."""

import math
from pathlib import Path

import numpy as np
import pypulseq as pp
import pytest
import torch

from mr1.pdg import lower
from mr1.seq import ArbitraryGradient, Label, Sequence, TrapezoidGradient
from mr1.seq.layout import label_values
from tests.helper import assert_same_sequence

FOV, N = 0.2, 16


def pulseq_flash(angle: float = 15.0, tr: float = 12e-3) -> pp.Sequence:
    """Get a spoiled 2D FLASH written with pypulseq, with LIN labels and a FOV definition."""
    system = pp.Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(math.radians(angle), duration=0.2e-3, system=system, use='excitation')
    dk = 1 / FOV
    gx = pp.make_trapezoid('x', flat_area=N * dk, flat_time=1.6e-3, system=system)
    adc = pp.make_adc(N, duration=gx.flat_time, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid('x', area=-gx.area / 2 - dk / 2, duration=1e-3, system=system)
    for line in range(N):
        gy = pp.make_trapezoid('y', area=(line - N // 2) * dk, duration=1e-3, system=system)
        gy_re = pp.make_trapezoid('y', area=-(line - N // 2) * dk, duration=1e-3, system=system)
        spoil = pp.make_trapezoid('x', area=4 * N * dk, duration=2e-3, system=system)
        rf.phase_offset = math.radians(0.5 * 117 * (line**2 + line + 2)) % (2 * math.pi)
        adc.phase_offset = rf.phase_offset
        seq.add_block(rf)
        seq.add_block(gx_pre, gy)
        seq.add_block(gx, adc, pp.make_label(type='SET', label='LIN', value=line))
        seq.add_block(gy_re, spoil)
        seq.add_block(pp.make_delay(tr - 4.4e-3))
    seq.set_definition('FOV', [FOV, FOV, 5e-3])
    return seq


@pytest.fixture(scope='module')
def flash() -> pp.Sequence:
    return pulseq_flash()


def test_blocks_match_the_file(flash: pp.Sequence) -> None:
    pseq = flash
    seq = Sequence.from_pypulseq(pseq)
    assert len(seq) == len(pseq.block_events)
    assert seq[0].rf is not None and seq[0].gx is None
    assert isinstance(seq[2].gx, TrapezoidGradient) and seq[2].adc is not None and seq[2].adc.num_samples == N
    assert Label('LIN', 1) in seq[2 + 5].labels
    torch.testing.assert_close(float(seq[0].rf.flip_angle), math.radians(15), rtol=1e-5, atol=0)  # 6 digits in the file
    torch.testing.assert_close(float(seq.duration), float(sum(pseq.block_durations.values())))
    assert seq.fov is not None and seq.fov.x == FOV
    assert seq[2].gx is seq[7].gx  # same [TRAP] row, same object
    assert seq.larmor_frequency is None  # a .seq file has no field strength
    assert Sequence.from_pypulseq(pseq, larmor_frequency=123e6).larmor_frequency == 123e6


def test_label_increments_become_absolute_labels() -> None:
    system = pp.Opts()
    pseq = pp.Sequence(system)
    pseq.add_block(pp.make_block_pulse(math.pi / 2, duration=1e-4, system=system))
    for _ in range(3):
        pseq.add_block(pp.make_adc(2, dwell=1e-5, system=system), pp.make_label(type='INC', label='LIN', value=2))
    assert label_values(Sequence.from_pypulseq(pseq), [1, 2, 3])['k1'].tolist() == [2, 4, 6]


def test_kspace_matches_pypulseq(flash: pp.Sequence) -> None:
    pseq = flash
    seq = Sequence.from_pypulseq(pseq)
    adcs = [i for i, block in enumerate(seq) if block.adc is not None]
    assert len(seq.rf_times().excitation) == N
    assert len(adcs) == N and len(seq.adc_times().samples) == N * N
    assert label_values(seq, adcs)['k1'].tolist() == list(range(N))
    k_adc = pseq.calculate_kspace()[0]  # (3, samples), x y z in 1/m
    np.testing.assert_allclose(seq.calculate_kspace().k_adc.numpy(), k_adc, atol=1e-2)


def test_arbitrary_and_extended_gradients() -> None:
    system = pp.Opts()
    pseq = pp.Sequence(system)
    pseq.add_block(pp.make_block_pulse(math.pi / 2, duration=1e-4, system=system))
    arbitrary = pp.make_arbitrary_grad('x', 1e5 * np.sin(np.linspace(0, np.pi, 21)), system=system)
    extended = pp.make_extended_trapezoid('y', times=np.array([0, 1e-4, 3e-4]), amplitudes=np.array([0, 1e5, 0]))
    pseq.add_block(arbitrary, extended)
    pseq.add_block(pp.make_adc(1, duration=1e-5, system=system))
    seq = Sequence.from_pypulseq(pseq)
    assert isinstance(seq[1].gx, ArbitraryGradient) and isinstance(seq[1].gy, ArbitraryGradient)
    total = seq.calculate_kspace().k[:, -1].flip(0)  # (z, y, x): every gradient follows the excitation
    # Pulseq plays arbitrary gradients piecewise-linearly between first, the raster samples and last.
    played = np.trapezoid(
        np.concatenate(([arbitrary.first], arbitrary.waveform, [arbitrary.last])),
        np.concatenate(([0.0], arbitrary.tt, [arbitrary.shape_dur])),
    )
    torch.testing.assert_close(total[2], torch.tensor(float(played), dtype=torch.float64), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(total[1], torch.tensor(float(extended.area), dtype=torch.float64), rtol=1e-4, atol=1e-3)


def test_oversampled_gradient_matches_pypulseq() -> None:
    system = pp.Opts()
    pseq = pp.Sequence(system)
    pseq.add_block(pp.make_block_pulse(math.pi / 2, duration=1e-4, system=system))
    ramp = pp.make_arbitrary_grad('x', np.array([0.0, 2e4, 4e4, 6e4, 8e4]), first=0.0, last=1e5, oversampling=True)
    down = pp.make_arbitrary_grad('x', np.array([1e5, 8e4, 6e4, 4e4, 2e4]), first=1e5, last=0.0, oversampling=True)
    pseq.add_block(ramp)
    pseq.add_block(down)
    pseq.add_block(pp.make_adc(1, duration=1e-5, system=system))
    seq = Sequence.from_pypulseq(pseq)
    assert seq[1].gx.oversampled
    torch.testing.assert_close(float(seq[1].duration), float(pseq.block_durations[2]))
    # pypulseq's waveforms()/calculate_kspace drop the edge points of oversampled gradients; .area is exact.
    k_end = float(seq.calculate_kspace().k[0, -1])
    torch.testing.assert_close(k_end, ramp.area + down.area, rtol=1e-6, atol=1e-6)


def test_rf_carrier_matches_pypulseq_rf_times() -> None:
    system = pp.Opts()
    pseq = pp.Sequence(system)
    rf = pp.make_sinc_pulse(math.radians(30), duration=2e-3, center_pos=0.3, system=system, use='excitation')
    rf.freq_offset, rf.phase_offset = 700.0, 0.3
    pseq.add_block(rf)
    pseq.add_block(pp.make_delay(1e-3))
    seq = Sequence.from_pypulseq(pseq)
    torch.testing.assert_close(float(seq[0].rf.center), pp.calc_rf_center(rf)[0])  # off-center pulse
    _, fp_excitation, *_ = pseq.rf_times()
    torch.testing.assert_close(seq.rf_times().excitation_offsets.numpy(), fp_excitation[:, :1], rtol=1e-6, atol=1e-9)
    phase = float(fp_excitation[1, 0])  # phase_offset + 2π f center
    torch.testing.assert_close(float(seq[0].rf.carrier()[1]), phase)
    torch.testing.assert_close(float(lower(seq).phase[0]) % (2 * math.pi), -phase % (2 * math.pi))  # conjugated


def test_adc_offsets_and_modulation_are_imported() -> None:
    system = pp.Opts()
    pseq = pp.Sequence(system)
    pseq.add_block(pp.make_block_pulse(math.pi / 2, duration=1e-4, system=system))
    modulation = np.array([0.0, 0.5, 1.0])
    adc = pp.make_adc(3, dwell=1e-5, freq_ppm=2.0, phase_ppm=1.0, phase_modulation=modulation, system=system)
    pseq.add_block(adc)
    imported = Sequence.from_pypulseq(pseq)[1].adc
    np.testing.assert_allclose(imported.phase_modulation.numpy(), modulation)
    assert float(imported.freq_ppm) == 2.0 and float(imported.phase_ppm) == 1.0


def test_triggers_are_imported() -> None:
    pseq = pulseq_flash()
    pseq.add_block(pp.make_trigger('physio1', duration=1e-3), pp.make_delay(1e-3))
    (trigger,) = Sequence.from_pypulseq(pseq)[-1].triggers
    assert trigger.channel == 'physio1' and trigger.kind == 'input' and float(trigger.duration) == pytest.approx(1e-3)


def test_file_roundtrip_through_mr1(tmp_path: Path) -> None:
    """A file read and written by mr1 keeps its events, labels and definitions."""
    system = pp.Opts()
    pseq = pulseq_flash()
    pseq.add_block(pp.make_sinc_pulse(math.radians(30), duration=2e-3, center_pos=0.3, system=system, use='refocusing'))
    pseq.add_block(
        pp.make_arbitrary_grad('x', 1e5 * np.sin(np.linspace(0, np.pi, 21)), system=system),
        pp.make_extended_trapezoid('y', times=np.array([0, 1e-4, 3e-4]), amplitudes=np.array([0, 1e5, 0])),
    )
    pseq.add_block(pp.make_arbitrary_grad('x', np.linspace(0, 8e4, 5), first=0.0, last=1e5, oversampling=True))
    pseq.add_block(pp.make_arbitrary_grad('x', np.linspace(1e5, 2e4, 5), first=1e5, last=0.0, oversampling=True))
    pseq.add_block(pp.make_adc(3, dwell=1e-5, freq_ppm=2.0, phase_modulation=np.array([0.0, 0.5, 1.0]), system=system))
    pseq.write(str(tmp_path / 'pypulseq.seq'))
    read = Sequence.read(tmp_path / 'pypulseq.seq', larmor_frequency=123e6)
    read.write(tmp_path / 'mr1.seq')
    loaded = Sequence.read(tmp_path / 'mr1.seq', larmor_frequency=123e6)
    assert_same_sequence(read, loaded)
    assert read.definitions.keys() == loaded.definitions.keys()
    assert all(np.array_equal(read.definitions[k], loaded.definitions[k]) for k in read.definitions)
    for expected, actual in zip(read.unique_events(), loaded.unique_events(), strict=True):
        assert type(expected) is type(actual)
        for (name, tensor), (_, loaded_tensor) in zip(expected.tensors(), actual.tensors(), strict=True):
            torch.testing.assert_close(loaded_tensor, tensor, msg=name)
    assert read[-5].rf.use == loaded[-5].rf.use == 'refocusing'
    assert loaded[-3].gx.oversampled and loaded[-5].rf.time is None


def test_from_pypulseq_writes_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pseq = pulseq_flash()
    monkeypatch.chdir(tmp_path)
    converted = Sequence.from_pypulseq(pseq)
    assert not list(tmp_path.iterdir())
    pseq.write(str(tmp_path / 'flash.seq'))
    read = Sequence.read(tmp_path / 'flash.seq')
    assert_same_sequence(read, converted)
