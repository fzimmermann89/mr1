"""Tests for `mr1.library`: every sequence builds, passes `check` and writes."""

import hashlib

import pytest
import torch

import mr1.library
from mr1.seq.pulseq import format_sequence

FILES = {
    'epi2d_fid': '057955f1ea65ef0b',
    'epi2d_se': 'df2586164b976e7e',
    'grpe_flash_dixon': '3d07075e656a2b87',
    'radial_flash': 'dfbffd7a3126fa3f',
    'spiral_flash': '65c6d953e373caa5',
    't1_inv_rec_gre_single_line': '24abe6c8878badc5',
    't1_inv_rec_se_single_line': '415955afc217d193',
    't1_molli_bssfp': '443eaab1f2e2b438',
    't1_radial_look_locker': '1af307af3fc1a0fe',
    't1_t2_spiral_cmrf': '48376db01885beec',
    't1rho_se_single_line': '82916ed3f00d9ee5',
    't2_multi_echo_se_single_line': '09dbc3cb3bf374f6',
    't2_t2prep_flash': '8eaf66058e9055c2',
    't2star_multi_echo_flash': 'fcc17d189878fc33',
}
"""The first 16 hex digits of the SHA-256 of each written sequence: changes to the files are deliberate."""


@pytest.mark.parametrize('name', mr1.library.__all__)
def test_library_sequence_is_valid(name: str) -> None:
    seq = getattr(mr1.library, name)()
    assert seq.check() == []
    assert hashlib.sha256(format_sequence(seq).encode()).hexdigest()[:16] == FILES[name]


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


@pytest.mark.parametrize(('name', 'tr', 'repetitions'), [('radial_flash', 10e-3, 148), ('epi2d_fid', 0.05, 1)])
def test_a_tensor_tr_is_differentiable(name: str, tr: float, repetitions: int) -> None:
    leaf = torch.tensor(tr, dtype=torch.float64, requires_grad=True)
    seq = getattr(mr1.library, name)(tr=leaf)
    assert isinstance(seq.definitions['TR'], float)  # definitions are numbers
    (gradient,) = torch.autograd.grad(seq.duration, leaf)
    assert float(gradient) == repetitions  # each repetition lasts one TR


def test_a_tensor_te_moves_the_samples() -> None:
    leaf = torch.tensor(3e-3, dtype=torch.float64, requires_grad=True)
    seq = mr1.library.spiral_flash(te=leaf)
    assert isinstance(seq.definitions['TE'], float)
    samples, excitations = seq.adc_times().samples, seq.rf_times().excitation
    first = samples[samples.detach() > excitations[0].detach()][0]  # the first sample after the noise scan
    excitation = excitations[excitations.detach() < first.detach()][-1]  # its excitation, after the dummies
    (gradient,) = torch.autograd.grad(first - excitation, leaf)
    assert float(gradient) == 1.0  # the time from the excitation to the sample grows with the echo time
