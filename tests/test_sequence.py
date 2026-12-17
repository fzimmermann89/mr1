"""Tests for the sequence data model: events, blocks and the sequence container."""

import copy
import math

import numpy as np
import pytest
import torch
from mr2.data import Rotation

from mr1.seq import (
    ADC,
    RF,
    ArbitraryGradient,
    Block,
    Label,
    Opts,
    Sequence,
    TrapezoidGradient,
    align,
    make_delay,
    make_label,
    make_rotation,
    make_soft_delay,
    make_trapezoid,
    make_trigger,
    rotate,
)
from mr1.seq.layout import label_values
from mr1.seq.pulseq import format_sequence, parse
from mr1.seq.timing import Timing
from tests.helper import excitation, pulse, trapezoid
from tests.sequences import flash


def test_numbers_and_arrays_become_tensors() -> None:
    gradient = ArbitraryGradient(waveform=np.ones(3, dtype=np.float32), first=np.float32(2.0), last=0.0, channel='x')
    assert gradient.first.dtype == torch.float64 and gradient.waveform.dtype == torch.float64
    gradient.delay = 5e-6  # also after construction
    assert isinstance(gradient.delay, torch.Tensor)
    assert gradient.oversampled is False and gradient.channel == 'x'  # bools and strings stay
    rf = RF(signal=[1.0 + 1j, 2.0], center=0.0)
    assert rf.signal.dtype == torch.complex128


def test_events_and_blocks_have_identity_semantics() -> None:
    rf = pulse(0.1, 1e-4)
    assert rf == rf and rf != copy.copy(rf)
    assert len({rf, copy.copy(rf)}) == 2  # hashable
    assert bool(Block.from_events(rf)) and bool(rf)  # no tensor-shaped truthiness
    assert repr(Block.from_events(rf, min_duration=torch.tensor(1e-3, requires_grad=True))) == 'Block(rf, min_duration)'


def test_block_duration_follows_its_events() -> None:
    gradient = trapezoid(10.0, 1e-3, 1e-4, delay=2e-4)
    block = Block.from_events(gradient, ADC(num_samples=4, dwell=1e-5))
    torch.testing.assert_close(float(block.duration), 1.4e-3)
    block.gx.flat_time = 5e-3  # an event in the block changes: the derived duration follows
    gradient.flat_time = 1.0  # the loose event: the block holds a copy
    torch.testing.assert_close(float(block.duration), 5.4e-3)
    block.min_duration = torch.tensor(1e-2, dtype=torch.float64)
    assert float(block.duration) == 1e-2


def test_block_holds_its_events_and_from_events_copies_them() -> None:
    rf, gy = pulse(0.1, 1e-4), make_trapezoid('y', area=50.0, duration=1e-3)
    held = Block(rf=rf, gy=gy, labels=(Label('LIN', 1),))
    assert held.rf is rf and held.gy is gy
    copied = Block.from_events(rf, gy)
    assert copied.rf is not rf and copied.gy is not gy and copied.gx is None
    with pytest.raises(TypeError):
        Block(rf)  # type: ignore[misc]  # keyword-only, so a gradient cannot land in the rf slot
    assert repr(Block.from_events(rf, Label('LIN', 1), 1e-3)) == 'Block(rf, labels, min_duration)'
    assert repr(Block.from_events(min_duration=1e-3)) == 'Block(min_duration)' and repr(Block()) == 'Block()'


def test_minimum_durations_become_one_delay() -> None:
    gx = make_trapezoid('x', area=100.0, duration=1e-3)
    inner = Block.from_events(min_duration=3e-3)
    block = Block.from_events(gx, make_delay(2e-3), 1e-3, inner)
    assert float(block.min_duration) == pytest.approx(3e-3)
    assert float(block.duration) == pytest.approx(3e-3)
    leaf = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    assert Block.from_events(make_delay(leaf)).min_duration is leaf


def test_from_events_keeps_a_copy_of_the_duration() -> None:
    duration = torch.tensor(2e-3, dtype=torch.float64)
    block = Block.from_events(make_trapezoid('x', area=100.0, duration=1e-3), min_duration=duration)
    duration += 5e-3
    assert float(block.duration) == pytest.approx(2e-3)
    trainable = torch.tensor(2e-3, dtype=torch.float64, requires_grad=True)
    assert Block.from_events(min_duration=trainable).min_duration is trainable


def test_soft_delay_excludes_delays_min_durations_and_events() -> None:
    soft = make_soft_delay('TE', default_duration=2e-3)
    for block in (
        Block(soft_delay=soft, min_duration=torch.tensor(5e-3, dtype=torch.float64)),
        Block(soft_delay=soft, min_duration=5e-3),
        Block(soft_delay=soft, gx=make_trapezoid('x', area=100.0, duration=1e-3)),
    ):
        seq = Sequence([block])
        assert [issue.event for issue in seq.check_timing()] == ['soft_delay']
        with pytest.raises(ValueError, match='Block 0 has a soft delay'):
            _ = seq.duration


def test_rf_integral_flip_angle_and_duration() -> None:
    torch.testing.assert_close(float(pulse(math.radians(30), 1e-4).flip_angle), math.radians(30))
    raster = RF(signal=1000.0 * torch.ones(10, dtype=torch.complex128), center=5e-6)  # raster centers
    torch.testing.assert_close(float(raster.integral().abs()), 1000.0 * 10e-6)
    torch.testing.assert_close(float(raster.end), 10e-6)
    off_raster = RF(signal=1.0 * torch.ones(2, dtype=torch.complex128), center=0.0, time=[0, 2.4e-6])
    torch.testing.assert_close(float(off_raster.end), 2.4e-6)  # explicit times end at the last sample
    time = torch.tensor([0.0, 2.4e-6], dtype=torch.float64, requires_grad=True)
    explicit = RF(signal=torch.ones(2, dtype=torch.complex128), center=0.0, time=time)
    assert torch.autograd.grad(explicit.duration, time)[0].tolist() == [0.0, 1.0]
    dwell = torch.tensor(1e-6, dtype=torch.float64, requires_grad=True)
    assert float(torch.autograd.grad(raster.replace(dwell=dwell).duration, dwell)[0]) == 10.0  # 10 samples


def test_rf_integral_is_differentiable_in_sample_times() -> None:
    time = torch.tensor([0.0, 1e-4], dtype=torch.float64, requires_grad=True)
    rf = RF(signal=1000.0 * torch.ones(2, dtype=torch.complex128), center=5e-5, time=time)
    (gradient,) = torch.autograd.grad(rf.flip_angle, time)
    torch.testing.assert_close(gradient, torch.tensor([-1.0, 1.0], dtype=torch.float64) * 2 * math.pi * 1000.0)


def test_raster_and_oversampled_gradients_use_first_and_last() -> None:
    raster = ArbitraryGradient(waveform=1e4 * torch.ones(4), first=0.0, last=0.0, dwell=1e-5, channel='x')
    times, _ = raster.corners()
    torch.testing.assert_close(times, torch.tensor([0.0, 0.5e-5, 1.5e-5, 2.5e-5, 3.5e-5, 4e-5], dtype=torch.float64))
    torch.testing.assert_close(float(raster.area), 1e4 * 3.5e-5)
    oversampled = ArbitraryGradient(
        waveform=1e4 * torch.ones(3), first=0.0, last=0.0, oversampled=True, dwell=5e-6, channel='x'
    )
    times, _ = oversampled.corners()
    torch.testing.assert_close(times, torch.tensor([0.0, 0.5e-5, 1e-5, 1.5e-5, 2e-5], dtype=torch.float64))
    torch.testing.assert_close(float(oversampled.end), 2e-5)


def test_sequence_is_a_list_of_blocks() -> None:
    seq = Sequence([excitation(), Block.from_events(min_duration=1e-3)], definitions={'FOV': [0.2, 0.2, 0.005]})
    assert isinstance(seq[0:1], Sequence) and seq[0:1].fov is not None
    seq.append(Block.from_events(min_duration=2e-3))
    del seq[1]
    assert len(seq) == 2
    torch.testing.assert_close(float(seq.duration), 1e-4 + 2e-3)
    assert repr(seq) == 'Sequence(2 blocks, 1 RF, 0 ADC)'
    assert float(
        Sequence([Block.from_events(min_duration=1e-3), Block.from_events(min_duration=2e-3)]).duration
    ) == pytest.approx(3e-3)
    with pytest.raises(ValueError, match='scalar'):
        Block.from_events(min_duration=torch.tensor([0.1]))


def test_copies_keep_sharing_and_do_not_share_metadata() -> None:
    signal = torch.full((2,), 1000.0 + 0j, requires_grad=True)
    rf = pulse(0.1, 1e-4)
    rf.signal = signal
    block = Block.from_events(rf, Label('LIN', 1))
    seq = Sequence(
        [block, Block.from_events(min_duration=1e-3), copy.copy(block)], definitions={'FOV': [0.2, 0.2, 0.005]}
    )
    for copied in (seq.to(torch.float32), seq.clone()):
        assert copied[0].rf is copied[2].rf and copied[0].rf is not rf
    assert seq.to(torch.float32)[0].rf.signal.dtype == torch.complex64
    assert seq.to(torch.float32)[0].rf.delay.dtype == torch.float64  # times keep their precision
    clone = seq.clone()
    assert clone[0].rf.signal.is_leaf and clone[0].rf.signal.requires_grad
    for derived in (clone, seq[:2], seq + Sequence()):
        derived.definitions['FOV'][0] = 0.4
        assert seq.definitions['FOV'][0] == 0.2
    assert seq.unique_events() == [block.rf]
    assert seq.parameters() == [signal]


def test_block_converts_a_min_duration() -> None:
    block = Block(min_duration=1e-3)
    assert isinstance(block.min_duration, torch.Tensor) and block.min_duration.dtype == torch.float64
    assert float(Sequence([block, block.replace(min_duration=2e-3)]).duration) == pytest.approx(3e-3)
    with pytest.raises(ValueError, match='scalar'):
        Block(min_duration=torch.zeros(2))
    for invalid in (-1e-3, math.nan, math.inf):
        with pytest.raises(ValueError, match='finite and nonnegative'):
            Block(min_duration=invalid)
        with pytest.raises(ValueError, match='finite and nonnegative'):
            Block.from_events(min_duration=invalid)
    for invalid in (True, Label('LIN', 1), make_trapezoid('x', area=100.0, duration=1e-3)):
        with pytest.raises(TypeError, match='number or a tensor'):
            Block(min_duration=invalid)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='number or a tensor'):
            Block.from_events(min_duration=invalid)  # type: ignore[arg-type]


def test_a_min_duration_at_the_event_end_gets_the_whole_derivative() -> None:
    """As a fixed duration would: the duration follows min_duration, not the event, where they meet."""
    for end in (0.0, 1e-3):
        minimum = torch.tensor(end, dtype=torch.float64, requires_grad=True)
        flat = torch.tensor(end - 2e-4 if end else 0.0, dtype=torch.float64, requires_grad=True)
        gx = make_trapezoid('x', amplitude=100.0, flat_time=1e-4, rise_time=1e-4)
        gx.flat_time = flat
        block = Block(gx=gx, min_duration=minimum) if end else Block(min_duration=minimum)
        for duration in (block.duration, Sequence([block]).duration):
            grads = torch.autograd.grad(duration, [minimum, flat], allow_unused=True)
            assert float(grads[0]) == 1.0
            assert grads[1] is None or float(grads[1]) == 0.0


def test_sharing_copy_and_replace() -> None:
    signal = torch.full((2,), 1000.0 + 0j, requires_grad=True)
    rf = pulse(0.1, 1e-4)
    rf.signal = signal
    gx = make_trapezoid('x', area=100.0, duration=1e-3)
    part = Sequence([Block(rf=rf, gx=gx), Block(gx=gx)])
    seq = part + part[:1]
    assert seq[2] is part[0]  # + and slicing share blocks, like a list
    repeated = 3 * part
    assert len(repeated) == 6 and repeated[4] is part[0] and len(part * 0) == 0 and len(part) == 2
    repeated *= 2
    assert len(repeated) == 12 and repeated[10] is part[0]
    assert len(part * np.int64(2)) == 4 and len(part * True) == 2  # any index type, like a list
    with pytest.raises(TypeError):
        part * 1.5  # type: ignore[operator]
    copied = seq.copy()
    copied[0].rf.phase_offset = 0.5
    assert seq[0].rf.phase_offset == 0 and copied[2].rf is copied[0].rf  # own events, sharing kept
    assert copied[1].gx is copied[0].gx and copied[0].rf.signal is signal  # tensors stay shared
    block = seq[0].copy()
    assert block.rf is not rf and block.gx is not gx and block.rf.signal is signal
    clone = seq[0].clone()
    assert clone.rf.signal is not signal and clone.rf.signal.is_leaf and clone.rf.signal.requires_grad
    shifted = seq[0].replace(rf=rf.replace(phase_offset=1.0))
    assert shifted.gx is gx and shifted.rf.phase_offset == 1.0 and rf.phase_offset == 0


def test_parameters_rejects_non_leaf_fields() -> None:
    angle = torch.tensor(0.5, requires_grad=True)
    seq = Sequence([Block.from_events(pulse(angle, 1e-4))])  # the amplitude is computed from the angle
    with pytest.raises(ValueError, match='not a leaf'):
        seq.parameters()
    assert len(seq.clone().parameters()) == 1


@pytest.mark.cuda
def test_durations_with_mixed_devices() -> None:
    seq = Sequence([excitation(), Block.from_events(ADC(num_samples=2, dwell=1e-5))]).to('cuda')
    seq[1].min_duration = torch.tensor(1e-3)  # a CPU tensor assigned after moving
    seq.append(Block.from_events(min_duration=1e-3))
    torch.testing.assert_close(float(seq.duration), 1e-4 + 2e-3)
    assert Timing(seq).duration.device.type == 'cuda'
    assert Sequence([Block.from_events(min_duration=1e-3)]).to('cuda')[0].duration.device.type == 'cuda'


def test_add_block_merges_a_block_with_events() -> None:
    gx = make_trapezoid('x', area=100.0, duration=1e-3)
    readout = Block.from_events(gx, Label('REV', 1), min_duration=2e-3)
    seq = Sequence()
    seq.add_block(readout, make_label('LIN', 3))
    assert seq[0].gx is not gx and float(seq[0].gx.amplitude) == float(gx.amplitude)
    assert seq[0].labels == (Label('REV', 1), Label('LIN', 3))
    assert float(seq[0].duration) == 2e-3 and readout.labels == (Label('REV', 1),)
    with pytest.raises(ValueError, match='only one gx'):
        seq.add_block(readout, gx)


def test_add_block_skips_none_and_takes_tensor_delays() -> None:
    seq = Sequence()
    seq.add_block(make_trapezoid('x', area=100.0, duration=1e-3), None, torch.tensor(2e-3, dtype=torch.float64))
    seq.add_block(make_delay(1e-3), None)
    assert float(seq[0].duration) == pytest.approx(2e-3) and float(seq.duration) == pytest.approx(3e-3)
    assert float(Sequence().duration) == 0.0


def test_add_block_places_events_and_keeps_a_snapshot() -> None:
    gx = make_trapezoid('x', area=100.0, duration=1e-3)
    gy = make_trapezoid('y', area=50.0, duration=1e-3)
    seq = Sequence(system=Opts())
    seq.add_block(gx, gy, make_label('LIN', 3), make_delay(2e-3))
    gy.amplitude = -gy.amplitude  # pypulseq style: change and add again
    gy.waveform = None  # an unrelated attribute does not reach the block either
    seq.add_block(gx, gy)
    first, second = seq
    assert first.gy is not gy and first.gx.channel == 'x' and first.gz is None
    assert float(first.gy.amplitude) == -float(second.gy.amplitude) > 0
    assert first.labels == (Label('LIN', 3),) and float(first.duration) == 2e-3
    with pytest.raises(ValueError, match='only one gx'):
        Block.from_events(gx, gx)
    with pytest.raises(ValueError, match="channel is 'x', 'y' or 'z'"):
        ArbitraryGradient(waveform=[0.0, 1.0], first=0.0, last=0.0, channel='w')


def test_sequences_combine_into_sequences() -> None:
    preparation = Sequence([excitation(), Block.from_events(min_duration=1e-3)], definitions={'FOV': [0.2, 0.2, 0.005]})
    readout = Sequence([Block.from_events(ADC(num_samples=4, dwell=1e-5))])
    seq = preparation + readout + readout.blocks * 2
    assert len(seq) == 5 and seq.definitions == preparation.definitions and seq[2] is seq[4]
    seq += readout
    assert len(seq) == 6 and len(preparation) == 2


def test_labels_are_operations_replayed() -> None:
    adc = ADC(num_samples=1, dwell=1e-5)
    blocks = [excitation(), Block.from_events(adc, Label('LIN', 5), Label('NAV', True))]
    blocks += [Block.from_events(adc, Label('LIN', 1, 'INC'), Label('SLC', 2)), Block.from_events(adc)]
    labels = label_values(Sequence(blocks), [1, 2, 3])
    assert labels['k1'].tolist() == [5, 6, 6] and labels['slice'].tolist() == [0, 2, 2]
    assert Label('NOSLC', 1).label == 'NOSCL'
    for invalid in (('FOO', 1, 'SET'), ('NAV', 1, 'INC'), ('LIN', 1.5, 'SET'), ('LIN', 1, 'ADD')):
        with pytest.raises(ValueError):
            Label(*invalid)  # type: ignore[arg-type]


def test_to_keeps_distinct_and_shared_rotations() -> None:
    first, second = make_rotation(phi=0.3), make_rotation(phi=1.2)
    seq = Sequence([Block.from_events(r, min_duration=1e-3) for r in (first, second, first)])
    for copied in (seq.to(torch.float32), seq.clone()):
        matrices = [b.rotation.as_matrix() for b in copied]
        assert not torch.allclose(matrices[0], matrices[1])
        assert copied[0].rotation is copied[2].rotation


def test_block_rotation_is_single() -> None:
    batched = Rotation.from_euler('z', torch.tensor([[0.1], [0.2]]))
    with pytest.raises(ValueError, match='single rotation'):
        Block.from_events(batched)


@pytest.mark.cuda
def test_analysis_on_cuda() -> None:
    seq = flash(8)
    on_gpu = seq.to('cuda')
    torch.testing.assert_close(on_gpu.calculate_kspace().k_adc.cpu(), seq.calculate_kspace().k_adc)
    torch.testing.assert_close(on_gpu.adc_times().samples.cpu(), seq.adc_times().samples)
    assert Sequence([Block.from_events(min_duration=1e-3)]).to('cuda').rf_times().excitation.device.type == 'cuda'


def test_align_passes_soft_delays_through() -> None:
    soft = make_soft_delay('TE', default_duration=1e-3)
    aligned = align(left=[soft, make_trapezoid('x', area=10.0, duration=1e-3)])
    assert aligned[0] is soft and not hasattr(soft, 'delay')


def test_pypulseq_script_idioms() -> None:
    """Idioms of pypulseq scripts (mrseq) that mr1.seq supports."""
    grad = make_trapezoid('x', area=100.0, duration=1e-3)
    grad.area = 50.0  # rescales the amplitude
    torch.testing.assert_close(float(grad.area), 50.0)
    grad.flat_area = 20.0
    torch.testing.assert_close(float(grad.flat_area), 20.0)
    assert float(grad.end) == pytest.approx(1e-3)
    seq = Sequence([Block.from_events(grad), Block.from_events(min_duration=2e-3)])
    copy_seq = Sequence()
    for block in seq:
        copy_seq.add_block(block)
    assert len(copy_seq) == 2 and copy_seq[0] is not seq[0] and copy_seq[0].gx is not seq[0].gx
    assert [g.channel for g in rotate(make_trapezoid('y', area=0.0, duration=1e-3), angle=0.5, axis='x')] == ['y', 'z']


def test_durations_follow_changes() -> None:
    grad = make_trapezoid('x', area=100.0, duration=1e-3)
    seq = Sequence()
    seq.add_block(grad)
    grad.flat_time = grad.flat_time + 1e-3  # the script's own event: the block holds a snapshot
    assert float(seq.duration) == pytest.approx(1e-3)
    seq[0].gx.delay += 1e-3  # an event in a block
    assert float(seq.duration) == pytest.approx(2e-3)
    seq[0].triggers += (make_trigger('physio1', duration=3e-3),)
    assert float(seq[1:].duration) == 0.0 and float(seq[:1].duration) == pytest.approx(3e-3)


def test_block_duration_follows_optimizer_steps() -> None:
    flat = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    block = Block.from_events(
        TrapezoidGradient(amplitude=1e3, rise_time=1e-4, flat_time=flat, fall_time=1e-4, channel='x')
    )
    assert block.duration.requires_grad
    with torch.no_grad():
        flat += 1e-3  # an optimizer step, in place
    assert float(block.duration.detach()) == pytest.approx(2.2e-3)


def test_a_delay_is_a_minimum_and_keeps_leaves() -> None:
    gx = make_trapezoid('x', area=100.0, duration=1e-3)
    block = Block.from_events(gx, make_delay(2e-3))
    assert float(block.duration) == pytest.approx(2e-3)
    block.gx.flat_time = 5e-3  # type: ignore[union-attr]
    assert float(block.duration) == pytest.approx(float(block.end))
    assert float(block.duration) > 5e-3
    leaf = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    assert Sequence([Block.from_events(make_delay(leaf))]).parameters() == [leaf]


def test_block_validation_and_label_order() -> None:
    gx = make_trapezoid('x', area=10.0, duration=1e-3)
    soft = make_soft_delay('TE', default_duration=2e-3)
    with pytest.raises(TypeError, match='Not an event'):
        Block.from_events(True)
    with pytest.raises(ValueError, match='nonnegative'):
        Block.from_events(-1e-3)
    with pytest.raises(ValueError, match='nonnegative'):
        Block.from_events(min_duration=-1e-3)
    with pytest.raises(ValueError, match='RF, gradient or ADC'):
        Block.from_events(gx, soft)
    with pytest.raises(ValueError, match='delays or min_duration='):
        Block.from_events(soft, 5e-3)
    with pytest.raises(ValueError, match='delays or min_duration='):
        Block.from_events(soft, min_duration=5e-3)
    # SET always precedes INC within a block, matching Pulseq semantics.
    block = Block.from_events(Label('LIN', 1, 'INC'), Label('LIN', 5, 'SET'))
    assert block.labels == (Label('LIN', 5, 'SET'), Label('LIN', 1, 'INC'))
    assert Label('ONCE', 2, 'SET').value == 2
    with pytest.raises(ValueError, match='cannot be incremented'):
        Label('ONCE', 1, 'INC')
    with pytest.raises(ValueError, match='0 or 1'):
        Label('NAV', 5)


def test_event_durations() -> None:
    adc = ADC(num_samples=10, dwell=1e-5, delay=2e-5, dead_time=1e-5)
    assert float(adc.duration) == pytest.approx(1e-4) and float(adc.end) == pytest.approx(1.3e-4)
    assert float(make_delay(2e-3).duration) == pytest.approx(2e-3)
    assert float(make_soft_delay('TE', default_duration=3e-3).duration) == pytest.approx(3e-3)


def test_rf_amplitude_assignment_keeps_autograd() -> None:
    rf = pulse(0.5, 1e-4)
    rf.signal.requires_grad_(True)
    rf.amplitude = 100.0
    rf.amplitude = 200.0
    assert rf.signal.requires_grad
    rf.amplitude = 0.0
    with pytest.raises(ValueError, match='zero RF signal'):
        rf.amplitude = 10.0


def test_concatenation_checks_system_and_definitions() -> None:
    t = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    seq = Sequence([Block.from_events(min_duration=t)], system=Opts(grad_raster_time=10e-6))
    seq.definitions['TotalDuration'] = seq.duration  # a non-leaf tensor survives slicing and cloning
    assert len(seq[0:1]) == 1 and len(seq.clone()) == 1
    other_system = Sequence([Block.from_events(min_duration=1e-3)], system=Opts(grad_raster_time=5e-6))
    other_definition = Sequence([Block.from_events(min_duration=1e-3)], definitions={'FOV': [0.1, 0.1, 0.005]})
    seq.definitions['FOV'] = [0.2, 0.2, 0.005]
    for other, match in ((other_system, 'different system limits'), (other_definition, 'Conflicting definition')):
        with pytest.raises(ValueError, match=match):
            _ = seq + other
        with pytest.raises(ValueError, match=match):
            seq += other
    assert len(seq) == 1
    seq += Sequence([Block.from_events(min_duration=1e-3)], definitions={'TE': 5e-3})
    assert seq.definitions['TE'] == 5e-3 and len(seq) == 2


def test_derived_sequences_keep_a_missing_larmor_frequency() -> None:
    for seq in (parse(format_sequence(flash(4))), Sequence([Block.from_events(min_duration=1e-3)], system=Opts())):
        seq.larmor_frequency = None
        for derived in (seq[:1], seq.clone(), seq.to('cpu'), seq + seq):
            assert derived.larmor_frequency is None and derived.system is seq.system


def test_self_concatenation() -> None:
    seq = Sequence([Block.from_events(min_duration=1e-3)] * 2)
    seq += seq
    assert len(seq) == 4
    seq.extend(seq)
    assert len(seq) == 8


def test_concatenation_rejects_different_rasters() -> None:
    fine = Opts(grad_raster_time=5e-6, rf_raster_time=5e-6, adc_raster_time=5e-6, block_duration_raster=5e-6)
    loaded = parse(format_sequence(Sequence([Block.from_events(min_duration=1e-3)], system=fine)))
    assert loaded.system is None and loaded.definitions['GradientRasterTime'] == 5e-6
    with pytest.raises(ValueError, match='different raster times'):
        _ = loaded + Sequence([Block.from_events(min_duration=1e-3)], system=Opts())
    assert (loaded + Sequence([Block.from_events(min_duration=1e-3)], system=fine)).system == fine
    assert len(Sequence() + loaded) == 1  # no system and no raster definitions: nothing to compare


def test_concatenation_merges_the_larmor_frequency() -> None:
    a = Sequence([Block.from_events(min_duration=1e-3)], system=Opts())
    a.larmor_frequency = None
    b = Sequence([Block.from_events(min_duration=2e-3)], larmor_frequency=127.7e6)
    in_place = a.clone()
    in_place += b
    for result in (a + b, b + a, in_place):
        assert result.larmor_frequency == 127.7e6 and result.system == Opts()
    assert a.larmor_frequency is None
    assert Sequence(system=Opts(b0=3.0)).larmor_frequency == Opts(b0=3.0).larmor_frequency
    with pytest.raises(ValueError, match='different Larmor frequencies'):
        _ = b + Sequence([Block.from_events(min_duration=1e-3)], larmor_frequency=63.9e6)


def test_soft_delays_query_and_apply() -> None:
    te1 = make_soft_delay('TE', offset=-1e-3, factor=2, default_duration=2e-3)  # TE = 6 ms
    te2 = make_soft_delay('TE', offset=-2e-3, factor=2, default_duration=1e-3)  # TE = 6 ms
    tr = make_soft_delay('TR', offset=-5e-3, factor=1, default_duration=10e-3)  # TR = 15 ms
    seq = Sequence([Block.from_events(te1), Block.from_events(te2), Block.from_events(tr)])
    delays = seq.soft_delays()
    assert float(delays['TE']) == pytest.approx(6e-3) and float(delays['TR']) == pytest.approx(15e-3)
    te_param = torch.tensor(10e-3, dtype=torch.float64, requires_grad=True)
    seq.apply_soft_delay(TE=te_param, TR=20e-3)
    assert float(seq[0].duration.detach()) == pytest.approx(4e-3)
    assert float(seq[1].duration.detach()) == pytest.approx(3e-3)
    assert float(seq[2].duration.detach()) == pytest.approx(15e-3)
    assert seq.duration.requires_grad
    (grad,) = torch.autograd.grad(seq.duration, te_param)
    assert float(grad) == pytest.approx(1.0)  # 1/2 + 1/2
    with pytest.raises(ValueError, match='Unknown soft delay'):
        seq.apply_soft_delay(TI=5e-3)
    with pytest.raises(ValueError, match='non-positive duration'):
        seq.apply_soft_delay(TE=1e-3)
    # Failed apply leaves existing durations untouched.
    assert float(seq[0].duration.detach()) == pytest.approx(4e-3)


def test_apply_soft_delay_leaves_sequences_that_share_blocks_alone() -> None:
    a = Sequence([Block(soft_delay=make_soft_delay('te', default_duration=1e-3))] * 2)
    b = a[:]
    b.apply_soft_delay(te=5e-3)
    assert float(a.duration) == pytest.approx(2e-3) and float(b.duration) == pytest.approx(10e-3)
    assert b[0].soft_delay is b[1].soft_delay  # sharing within the sequence stays


def test_concatenation_keeps_the_definitions_dict() -> None:
    seq = Sequence([Block()], definitions={'FOV': [0.2, 0.2, 0.005]})
    definitions = seq.definitions
    seq += Sequence([Block()], definitions={'TE': 5e-3})
    assert seq.definitions is definitions and list(definitions) == ['TE', 'FOV']


def test_min_duration_follows_the_events() -> None:
    short = make_trapezoid('x', area=100.0, duration=1e-3)
    long = make_trapezoid('x', area=100.0, duration=3e-3)
    block = Block(gx=short, min_duration=2e-3)
    assert float(block.duration) == pytest.approx(2e-3)  # at least the minimum
    assert float(block.replace(gx=long).duration) == pytest.approx(3e-3)  # grows with the events
    assert float(Sequence([block, block.replace(gx=long)]).duration) == pytest.approx(5e-3)


def test_timing_landmarks() -> None:
    """RF and ADC delays count, ADC dead time only affects the block end."""
    delay = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)
    seq = Sequence()
    seq.add_block(RF(signal=[1.0, 1.0], delay=2e-6, center=1e-6, dwell=1e-6))
    seq.add_block(make_delay(delay))
    seq.add_block(ADC(num_samples=4, dwell=1e-6, delay=3e-6, dead_time=2e-6))
    timing = seq.timing()
    assert timing.rf_blocks == [0] and timing.adc_blocks == [2]
    assert float(timing.at(0, 'rf_center').detach()) == pytest.approx(3e-6)
    assert float(timing.at(2, 'end').detach()) == pytest.approx(float(seq.duration.detach()))
    center = timing.at(2, 'adc_center')
    torch.testing.assert_close(center, seq.adc_times().samples.mean())
    delta = timing.interval(0, 2, 'rf_center', 'adc_center')
    torch.testing.assert_close(delta, -timing.interval(2, 0, 'adc_center', 'rf_center'))
    assert torch.autograd.grad(delta, delay)[0].item() == 1
    with pytest.raises(ValueError, match='no rf_center'):
        timing.at(1, 'rf_center')
    with pytest.raises(IndexError):
        timing.at(-1)
