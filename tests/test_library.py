"""Tests for `mr1.library`: every sequence builds, passes `check` and writes."""

import pytest

import mr1.library
from mr1.seq.pulseq import format_sequence


@pytest.mark.parametrize('name', mr1.library.__all__)
def test_library_sequence_is_valid(name: str) -> None:
    seq = getattr(mr1.library, name)()
    assert seq.check() == []
    assert '[BLOCKS]' in format_sequence(seq)


def test_multislice_spin_echo_epi_refocuses_each_slice() -> None:
    seq = mr1.library.epi2d_se(n_slices=2)
    pulses = [(float(block.rf.freq_offset), block.rf.use) for block in seq if block.rf is not None]
    excitations = [offset for offset, use in pulses if use == 'excitation']
    refocusings = [offset for offset, use in pulses if use == 'refocusing']
    assert excitations[0] < 0 < excitations[1] and refocusings[0] < 0 < refocusings[1]


@pytest.mark.parametrize(
    ('name', 'parameters'),
    [
        ('t2_t2prep_flash', {'t2_prep_echo_times': (0, 0.045, 0.1)}),
        ('t1_molli_bssfp', {'inversion_times': (0.1, 0.1234567)}),
        ('t1_t2_spiral_cmrf', {'t2_prep_echo_times': (0.03, 0.0555, 0.1)}),
        ('t2star_multi_echo_flash', {'min_cardiac_trigger_delay': 0.1234567}),
        ('t1rho_se_single_line', {'spin_lock_times': (0.0, 0.0251234)}),
    ],
)
def test_preparation_and_trigger_delays_are_on_the_raster(name: str, parameters: dict) -> None:
    seq = getattr(mr1.library, name)(**parameters)
    assert seq.check() == []


def test_cmrf_reports_the_played_tr() -> None:
    seq = mr1.library.t1_t2_spiral_cmrf(tr=12.003e-3)
    assert seq.definitions['TR'] == pytest.approx(12.0e-3, abs=1e-12)  # on the 10 us raster


@pytest.mark.parametrize(
    ('name', 'parameter'),
    [
        ('t1_inv_rec_gre_single_line', 'inversion_times'),
        ('t1_inv_rec_se_single_line', 'inversion_times'),
        ('t1rho_se_single_line', 'spin_lock_times'),
        ('t2_t2prep_flash', 't2_prep_echo_times'),
        ('t2_multi_echo_se_single_line', 'echo_times'),
    ],
)
def test_empty_contrast_lists_are_refused(name: str, parameter: str) -> None:
    with pytest.raises(ValueError, match='at least one'):
        getattr(mr1.library, name)(**{parameter: ()})
