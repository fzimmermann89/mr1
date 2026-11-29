"""Tests for operations on gradients: scaling, adding and rotating, against pypulseq."""

import math

import numpy as np
import pypulseq as pp
import pytest
import torch
from mr2.data import Rotation
from scipy.spatial.transform import Rotation as ScipyRotation

from mr1.seq import (
    ArbitraryGradient,
    Block,
    Opts,
    Sequence,
    TrapezoidGradient,
    add_gradients,
    make_arbitrary_grad,
    make_extended_trapezoid,
    make_rotation,
    make_trapezoid,
    rotate,
    scale_grad,
    split_gradient,
    split_gradient_at,
)
from mr1.seq.rotation import quaternion_to_rotation, rotation_to_quaternion
from tests.helper import excitation, pypulseq_waveform


def assert_same_waveforms(ours: list, theirs: list) -> None:
    """Assert that two lists of gradients play the same waveforms on the same channels, in any order."""
    ours, theirs = sorted(ours, key=lambda g: g.channel), sorted(theirs, key=lambda g: g.channel)
    assert [g.channel for g in ours] == [g.channel for g in theirs]
    times = np.linspace(0, 3e-3, 601)
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(a.sample(torch.tensor(times)).numpy(), pypulseq_waveform(b, times), atol=1e-6 * 1e5)


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_rotate_matches_pypulseq(axis: str) -> None:
    system = Opts()
    kwargs = {'area': 300.0, 'duration': 1e-3}
    ours = [make_trapezoid(c, **kwargs, system=system) for c in 'xyz']
    theirs = [pp.make_trapezoid(c, **kwargs, system=pp.Opts()) for c in 'xyz']
    for selected in ([0], [0, 1], [1, 2], [0, 1, 2]):
        rotated = rotate(*(ours[i] for i in selected), angle=0.3, axis=axis, system=system)
        expected = pp.rotate(*(theirs[i] for i in selected), angle=0.3, axis=axis)
        assert_same_waveforms(rotated, expected)


def test_rotate_adds_parts_with_different_timing() -> None:
    gx = make_trapezoid('x', area=300.0, duration=1e-3)
    gy = make_trapezoid('y', area=100.0, duration=2e-3, delay=1e-4)
    rotated = rotate(gx, gy, angle=math.radians(30), axis='z')
    expected = pp.rotate(
        pp.make_trapezoid('x', area=300.0, duration=1e-3),
        pp.make_trapezoid('y', area=100.0, duration=2e-3, delay=1e-4),
        angle=math.radians(30),
        axis='z',
    )
    assert all(isinstance(g, ArbitraryGradient) and g.time is not None for g in rotated)  # extended trapezoids
    assert_same_waveforms(rotated, expected)


def test_add_gradients() -> None:
    a = make_trapezoid('x', area=100.0, duration=1e-3)
    same = add_gradients([a, scale_grad(a, 2.0)])
    assert isinstance(same, TrapezoidGradient) and float(same.amplitude) == pytest.approx(3 * float(a.amplitude))
    extended = make_extended_trapezoid('x', [0.0, 1e5, 0.0], [0.0, 5e-4, 1e-3])
    total = add_gradients([a, extended])
    torch.testing.assert_close(total.area, a.area + extended.area)
    raster = make_arbitrary_grad('x', 1e5 * torch.sin(torch.linspace(0, math.pi, 50)), first=0.0, last=0.0)
    sampled = add_gradients([raster, a])
    assert isinstance(sampled, ArbitraryGradient) and sampled.time is None
    torch.testing.assert_close(float(sampled.area), float(raster.area + a.area), rtol=2e-2, atol=0)
    with pytest.raises(ValueError, match='different channels'):
        add_gradients([a, make_trapezoid('y', area=100.0, duration=1e-3)])


def test_add_split_oversampled_gradient() -> None:
    """Samples on the boundary of two gradients count once."""
    gradient = make_arbitrary_grad('x', [0, 2e4, 4e4, 6e4, 8e4], first=0, last=1e5, oversampling=True)
    total = add_gradients(list(split_gradient_at(gradient, 1e-5)))
    assert isinstance(total, ArbitraryGradient) and total.oversampled
    torch.testing.assert_close(total.waveform, gradient.waveform)
    torch.testing.assert_close(total.first, gradient.first)
    torch.testing.assert_close(total.last, gradient.last)


@pytest.mark.parametrize(('rise_time', 'fall_time'), [(0.0, 1e-4), (1e-4, 0.0), (0.0, 0.0)])
def test_split_zero_trapezoid_with_zero_length_ramps(rise_time: float, fall_time: float) -> None:
    gradient = TrapezoidGradient(0.0, rise_time, 1e-3, fall_time, channel='x')
    first, second = split_gradient_at(gradient, 5e-4)
    assert float(first.duration) == pytest.approx(5e-4)
    assert float(second.delay + second.duration) == pytest.approx(float(gradient.duration))


def test_block_rotation_equals_projected_gradients() -> None:
    gx = make_trapezoid('x', area=300.0, duration=1e-3)
    gz = make_trapezoid('z', area=-50.0, duration=1e-3)
    rotation = Rotation.from_euler('xyz', torch.tensor([0.2, -0.4, 0.7]))
    exact = Sequence([excitation(), Block.from_events(gx, gz, rotation)])
    projected = Sequence([excitation(), Block.from_events(*rotate(gx, gz, rotation=rotation))])
    torch.testing.assert_close(exact.calculate_kspace().k, projected.calculate_kspace().k, rtol=1e-6, atol=1e-6)
    unrotated = Sequence([excitation(), Block.from_events(gx, gz)]).calculate_kspace().k
    # The rotation comes from float32 Euler angles, so it preserves norms to about 1e-7.
    torch.testing.assert_close(exact.calculate_kspace().k.norm(dim=0), unrotated.norm(dim=0), rtol=1e-6, atol=1e-9)


ROTATION_FORMS = [
    ({'phi': 0.3}, ScipyRotation.from_euler('z', 0.3)),
    ({'phi': 4.0, 'theta': -0.5}, ScipyRotation.from_euler('z', 4.0) * ScipyRotation.from_euler('y', -0.5)),
    ({'axis': [1.0, 2.0, 3.0], 'angle': 0.7}, ScipyRotation.from_rotvec(0.7 * np.array([1, 2, 3]) / np.sqrt(14))),
    ({'quaternion': [0.9, 0.1, -0.2, 0.3]}, ScipyRotation.from_quat([0.9, 0.1, -0.2, 0.3], scalar_first=True)),
    ({'rot_matrix': ScipyRotation.from_euler('xyz', [0.4, -1.0, 2.0]).as_matrix()}, None),
]


@pytest.mark.parametrize(('kwargs', 'expected'), ROTATION_FORMS)
def test_make_rotation_matches_scipy(kwargs: dict, expected: ScipyRotation | None) -> None:
    xyz = make_rotation(**kwargs).as_matrix().to(torch.float64).flip(0).flip(1)
    want = kwargs['rot_matrix'] if expected is None else expected.as_matrix()
    np.testing.assert_allclose(xyz.numpy(), want, atol=1e-6)
    stored = quaternion_to_rotation(torch.tensor(rotation_to_quaternion(make_rotation(**kwargs))))  # file round trip
    torch.testing.assert_close(stored.as_matrix().to(torch.float64), xyz.flip(0).flip(1), atol=1e-6, rtol=0)


def test_make_rotation_rejects_bad_input() -> None:
    rotation = make_rotation(phi=0.3)
    for kwargs, match in [
        ({}, 'exactly one'),
        ({'phi': 0.1, 'angle': 0.2}, 'exactly one'),
        ({'theta': 0.1}, 'theta needs phi'),
        ({'phi': math.nan}, 'finite'),
        ({'axis': [1.0, 0, 0]}, 'go together'),
        ({'axis': [0.0, 0, 0], 'angle': 0.1}, 'not all zero'),
        ({'quaternion': [0.0, 0, 0, 0]}, 'not all zero'),
        ({'rot_matrix': np.diag([1.0, 1.0, -1.0])}, 'improper'),
        ({'rot_matrix': np.ones((3, 3))}, 'not orthogonal'),
    ]:
        with pytest.raises(ValueError, match=match):
            make_rotation(**kwargs)
    with pytest.raises(ValueError, match='only one rotation'):
        Block.from_events(rotation, rotation)


@pytest.mark.parametrize(
    ('rotation', 'form'),
    [(0.4, {'phi': 0.4}), ([0.4, -1.2], {'phi': 0.4, 'theta': -1.2}),
     ([0.9, 0.1, -0.2, 0.3], {'quaternion': [0.9, 0.1, -0.2, 0.3]}),
     (np.eye(3)[[1, 2, 0]], {'rot_matrix': np.eye(3)[[1, 2, 0]]})],
)  # fmt: skip
def test_rotate_matches_pypulseq_rotate_3d(rotation: object, form: dict) -> None:
    kwargs = {'area': 300.0, 'duration': 1e-3}
    ours = rotate(*(make_trapezoid(c, **kwargs) for c in 'xz'), rotation=make_rotation(**form))
    theirs = pp.rotate_3d(*(pp.make_trapezoid(c, **kwargs) for c in 'xz'), rotation=np.asarray(rotation))
    assert_same_waveforms(ours, theirs)


def test_rotation_extension_equals_rotate() -> None:
    gx, gz = make_trapezoid('x', area=300.0, duration=1e-3), make_trapezoid('z', area=-50.0, duration=1e-3)
    rotation = make_rotation(axis=[1.0, -2.0, 0.5], angle=1.1)
    seq = Sequence([excitation()])
    seq.add_block(gx, gz, rotation)
    projected = Sequence([excitation(), Block.from_events(*rotate(gx, gz, rotation=rotation))])
    torch.testing.assert_close(seq.calculate_kspace().k, projected.calculate_kspace().k, rtol=1e-6, atol=1e-6)


def test_split_gradients_add_back_up() -> None:
    gx = make_trapezoid('x', area=100.0, duration=1e-3)
    for parts in (split_gradient_at(gx, gx.duration / 2), split_gradient(gx)):
        recombined = add_gradients(list(parts))  # no doubling at the boundaries
        assert float(recombined.amplitude) == pytest.approx(float(gx.amplitude))
        assert float(recombined.area) == pytest.approx(float(gx.area))
    oversampled = make_arbitrary_grad('x', [0.0, 2e4, 4e4, 6e4, 8e4], first=0.0, last=1e5, oversampling=True)
    first, second = split_gradient_at(oversampled, torch.tensor(1e-5))
    assert isinstance(first, ArbitraryGradient) and isinstance(second, ArbitraryGradient)
    assert first.oversampled and second.oversampled and len(first.waveform) % 2 == len(second.waveform) % 2 == 1
    assert float(first.area + second.area) == pytest.approx(float(oversampled.area))
    raster = make_arbitrary_grad('x', np.linspace(0.0, 1e5, 20), first=0.0, last=1e5)
    first, second = split_gradient_at(raster, raster.duration / 2)
    assert float(first.area + second.area) == pytest.approx(float(raster.area))


def test_add_gradients_rejects_a_discontinuity() -> None:
    g1 = make_extended_trapezoid('x', [0.0, 1e4], [0.0, 5e-4])
    g2 = make_extended_trapezoid('x', [0.0, 1e4, 0.0], [6e-4, 8e-4, 1e-3])
    with pytest.raises(ValueError, match='discontinuity'):
        add_gradients([g1, g2])


def test_rotation_angles() -> None:
    assert len(rotate(make_trapezoid('x', area=100.0, duration=1e-3), angle=torch.tensor(0.5), axis='z')) == 2
    torch.testing.assert_close(
        make_rotation(phi=7.0).as_matrix(), make_rotation(phi=7.0 - 2 * math.pi).as_matrix(), atol=1e-12, rtol=0
    )
