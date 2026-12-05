"""Convergence diagnostics of the simulation settings."""

import math

import pytest
import torch

from mr1.model.convergence import (
    TOTAL,
    ADCDifference,
    ConvergenceEntry,
    ConvergenceReport,
    check_convergence,
    compare_adcs,
    component_maps,
    simulate_adcs,
)
from mr1.pdg import Pruning
from tests.sequences import flash

SPOILER_TISSUE = {'m0': torch.linspace(0.4, 1, 4).expand(1, 4, 4), 't1': torch.tensor(0.8), 't2': torch.tensor(0.08)}
"""The point-grid FLASH of `test_point_grid_flash_spoiler_rephasing`: default pruning within 1% of no pruning."""


def test_compare_adcs_phase_and_weak_adcs() -> None:
    reference = torch.tensor([10, 10j, 1, 1e-3], dtype=torch.complex128).repeat_interleave(2)  # 4 ADCs of 2 samples
    phase = torch.tensor([0.1, 0.1, 0.1, 3.0], dtype=torch.float64).repeat_interleave(2)
    signal = reference * torch.polar(torch.ones_like(phase), phase)
    difference = compare_adcs(signal, reference, [2, 2, 2, 2], phase_floor=0.05)
    torch.testing.assert_close(difference.phase[:3], torch.full((3,), 0.1, dtype=torch.float64))
    assert math.isnan(difference.phase[3])
    assert difference.weak.tolist() == [False, False, False, True]
    # relative to the strongest ADC: the phase flip of the weak ADC is a tiny error
    chord = 2 * math.sin(0.05)
    expected = torch.tensor([chord, chord, chord / 10, 2e-4 * math.sin(1.5)], dtype=torch.float64)
    torch.testing.assert_close(difference.error, expected)
    assert difference.max_phase == pytest.approx(0.1)
    assert difference.rms_phase == pytest.approx(0.1)
    assert difference.relative_error == pytest.approx(float((signal - reference).norm() / reference.norm()))


def test_compare_adcs_shapes_and_undefined_phase() -> None:
    signal = torch.ones(4, 2, dtype=torch.complex128)
    with pytest.raises(ValueError, match='same shape'):
        compare_adcs(signal, signal.T, [2, 2])  # swapped samples and coils
    torch.testing.assert_close(compare_adcs(signal[:, :1], signal[:, 0], [2, 2]).error, torch.zeros(2).double())
    # no signal in a strong ADC, and orthogonal coil signals: no phase rather than a perfect one
    other = torch.tensor([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=torch.complex128)
    reference = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=torch.complex128)
    difference = compare_adcs(other, reference, [2, 2])
    assert difference.phase.isnan().all()
    assert math.isnan(difference.rms_phase) and math.isnan(difference.max_phase)
    empty = compare_adcs(torch.zeros(0, 1, dtype=torch.complex64), torch.zeros(0, 1, dtype=torch.complex64), [])
    assert empty.max_error == 0 and empty.relative_error == 0


def _difference(signal: float, reference: float) -> ADCDifference:
    return compare_adcs(torch.tensor([complex(signal)]), torch.tensor([complex(reference)]), [1])


def test_status_compares_differences_in_signal_units() -> None:
    """Loose 4 and tight 2 differ by 2, more than tight differs from the reference 1, although both are 100%."""
    tight = ConvergenceEntry('tight', 0, 'tight', TOTAL, _difference(2, 2), _difference(2, 1), 1, 0.0)
    loose = ConvergenceEntry('pruning', 0, 'loose', TOTAL, _difference(4, 2), _difference(4, 1), 1, 0.0)
    near = ConvergenceEntry('pruning', 1, 'near', TOTAL, _difference(2.5, 2), _difference(2.5, 1), 1, 0.0)
    report = ConvergenceReport((tight, loose, near), (1,), 1e-3)
    assert loose.to_tight.max_error == tight.to_reference.max_error == 1  # type: ignore[union-attr]
    assert report.status(loose) == 'not converged'
    assert report.status(near) == 'within reference error'


def test_compare_adcs_without_reference_signal() -> None:
    zero = torch.zeros(4, dtype=torch.complex64)
    assert compare_adcs(zero, zero, [2, 2]).max_error == 0
    assert compare_adcs(zero + 1, zero, [2, 2]).max_error == math.inf
    with pytest.raises(ValueError, match='add up'):
        compare_adcs(zero, zero, [3, 2])


def test_component_maps() -> None:
    maps = {'m0': torch.ones(2, 1, 1, 3), 't1': torch.tensor(1.0), 'initial': None}
    second = component_maps(maps, 1)
    assert second['m0'].tolist() == [[[[0, 0, 0]]], [[[1, 1, 1]]]]
    assert second['initial'] is None and second['t1'] is maps['t1']
    with pytest.raises(ValueError, match='out of range'):
        component_maps(maps, 2)


def test_components_add_up_without_pruning() -> None:
    """Without pruning the signal is linear in the magnetization: the components add up to the total."""
    maps = SPOILER_TISSUE | {
        'm0': torch.stack((SPOILER_TISSUE['m0'][0], 0.5 * SPOILER_TISSUE['m0'][0].flip(-1))),
        'chemical_shift': torch.tensor([[[[0.0]]], [[[300.0]]]]),
    }
    simulation = simulate_adcs(flash(4), maps, {'a': 0, 'b': 1}, voxel_shape='point', pruning=Pruning.none())
    signals = simulation.signals
    torch.testing.assert_close(signals['a'] + signals['b'], signals[TOTAL])
    assert simulation.state_count > 0


def test_default_pruning_converges_on_spoiled_flash() -> None:
    reference = simulate_adcs(flash(4), SPOILER_TISSUE, voxel_shape='point', pruning=Pruning.none()).signals[TOTAL]
    report = check_convergence(
        flash(4),
        SPOILER_TISSUE,
        {'pruning': [Pruning(), Pruning.none()], 'slice_samples': [1, 3]},
        reference=reference * 1.02,  # an independent reference with a 2% error of its own
        tolerance=1e-6,
        voxel_shape='point',
    )
    assert report.reference_error() == pytest.approx(0.02 / 1.02, rel=1e-4)  # relative to the reference
    default = report.entry('pruning', 0)
    assert 0 < default.to_tight.relative_error < 0.01  # as test_point_grid_flash_spoiler_rephasing
    assert report.status(default) == 'within reference error'
    # Without slice-selective pulses or gradients in z, the samples along z all see the same.
    assert report.entry('slice_samples', 0).to_tight.max_error < 1e-6
    assert report.status(report.entry('slice_samples', 0)) == 'converged'
    assert report.status(report.entry('tight')) == 'tight, unconverged'
    assert report.entry('loosest').state_count < report.entry('tight').state_count
    assert 'within reference error' in str(report)


def test_reference_sharing_an_approximation_is_closer() -> None:
    """A reference that prunes as the default does agrees with it, not with the tightest setting."""
    default = simulate_adcs(flash(4), SPOILER_TISSUE, voxel_shape='point').signals[TOTAL]
    report = check_convergence(
        flash(4),
        SPOILER_TISSUE,
        {'pruning': [Pruning(), Pruning.none()]},
        reference=default,
        tolerance=1e-6,
        voxel_shape='point',
    )
    entry = report.entry('pruning', 0)
    assert entry.to_reference is not None and entry.to_reference.max_error == 0
    assert report.status(entry) == 'closer to reference'


def test_convergence_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match='both ladders and options'):
        check_convergence(flash(4), SPOILER_TISSUE, {'pruning': [Pruning()]}, pruning=Pruning())
    with pytest.raises(ValueError, match='unknown components'):
        check_convergence(flash(4), SPOILER_TISSUE, {'pruning': [Pruning()]}, reference={'a': torch.zeros(1)})
