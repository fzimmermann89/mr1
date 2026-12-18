"""Regression tests for the player, run with pytest vscode/."""

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from player import acquire, inspect, load, main, measure, probe, reconstruct

import mr1.seq as pp


def test_source(tmp_path: Path) -> None:
    """Map repeated additions back to the original, untouched script and Pulseq rows."""
    path = tmp_path / 'echo.py'
    path.write_text(
        """import mr1.seq as pp
sequence = pp.Sequence(system=pp.Opts())
if __name__ == '__main__':
    for i in range(2):
        sequence.add_block(pp.make_delay(0.001))
""",
        encoding='utf-8',
    )
    init = pp.Block.__init__
    seq, sites = load(path)
    assert pp.Block.__init__ is init
    assert sites == [[(str(path), 4)]] * 2
    export = path.with_suffix('.seq')
    seq.write(export)
    seq, sites = load(export)
    rows = export.read_text(encoding='utf-8').splitlines()
    assert [int(rows[site[0][1]].split()[0]) for site in sites] == [1, 2]


def test_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed edit and a same-size helper change both work in one interpreter."""
    monkeypatch.chdir(tmp_path)
    entry = tmp_path / 'scan.py'
    helper = tmp_path / 'replay_settings.py'
    helper.write_text('delay = 0.001')
    entry.write_text(
        'import mr1.seq as pp\nfrom replay_settings import delay\nseq = pp.Sequence([pp.Block(min_duration=delay)])'
    )

    def edits():
        helper.write_text('delay = ?')
        yield '{"kind":"reload"}'
        helper.write_text('delay = 0.002')
        yield '{"kind":"reload"}'

    monkeypatch.setattr('sys.stdin', edits())
    output = io.StringIO()
    main(entry, output, tmp_path)
    first, failure, fixed = map(json.loads, output.getvalue().splitlines())
    assert str(helper) in first['imports']
    assert 'replay_settings.py' in failure['detail']
    assert first['duration'] == pytest.approx(1)
    assert failure['kind'] == 'failure'
    assert fixed['duration'] == pytest.approx(2)


def test_spin() -> None:
    """90° excitation, 1/4 cycle of x dephasing, transverse decay and recovery."""
    seq = pp.Sequence()
    seq.add_block(pp.make_block_pulse(math.pi / 2, duration=1e-3, use='excitation'))
    seq.add_block(pp.make_trapezoid('x', area=25, duration=1e-3))
    seq.add_block(pp.make_adc(10, dwell=1e-5))
    trace = np.array(probe(seq, seq.timing(), [10, 0, 0], 0, 1000, 80))
    center = float(seq[0].rf.delay + seq[0].rf.center) * 1000
    before, after = trace[np.isclose(trace[:, 0], center, atol=1e-9, rtol=0)]
    np.testing.assert_allclose(before[1:], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(after[1:], [0, 1, 0], atol=1e-6)
    dt = trace[-1, 0] - center
    np.testing.assert_allclose(trace[-1, 1:], [-math.exp(-dt / 80), 0, 1 - math.exp(-dt / 1000)], atol=1e-6)
    for sample in seq.adc_times().samples:
        assert np.any(np.isclose(trace[:, 0], float(sample) * 1000))


def test_measure() -> None:
    """A symmetric pulse has its area centroid halfway through the interval."""
    seq = pp.Sequence()
    seq.add_block(pp.make_trapezoid('x', area=25, duration=1e-3))
    interval = measure(seq.timing(), first=0, last=0, to_event='end')
    assert interval['interval_ms'] == pytest.approx(1)
    np.testing.assert_allclose(interval['m0_xyz_per_m'], [25, 0, 0])
    np.testing.assert_allclose(interval['m1_xyz_ms_per_m'], [12.5, 0, 0])


def test_timing() -> None:
    """Report a timing issue at the correct zero-based block."""
    seq = pp.Sequence(system=pp.Opts())
    seq.add_block(pp.make_delay(0.001))
    seq.add_block(pp.make_delay(0.001001))
    data = inspect(seq, [[], []])
    assert data['issues'][0]['block'] == 1
    assert data['blocks'][1]['start'] == pytest.approx(1)


@torch.no_grad()
def test_radial(tmp_path: Path) -> None:
    """Keep the bundled demo playable and verify repeated DC points share a cell."""
    seq, sources = load(Path(__file__).with_name('radial.py'))
    data = inspect(seq, sources)
    assert not data['issues']
    assert len(data['adc']) == len(data['points']) == 48 * 128
    assert len(sources[2]) == 2
    acquisition = acquire(seq)
    result = reconstruct(acquisition)
    image = np.array(Image.open(io.BytesIO(base64.b64decode(result['frames'][0]))))
    assert image.shape == (64, 64)
    assert image[:5, :5].mean() < 0.4 * image[32, 32]

    assert reconstruct(acquisition, 'tv', {'iterations': 2})['shape'] == (64, 64)
    with pytest.raises(ValueError, match='at least two frames'):
        reconstruct(acquisition, 'low_rank')

    original = acquisition[0].data.clone()
    script = tmp_path / 'custom.py'
    for frames in (2, 3):
        script.write_text(
            f'import torch\ndef reconstruct(kdata):\n    kdata.data.zero_()\n    return torch.ones({frames}, 4, 5)\n'
        )
        result = reconstruct(acquisition, script.name, script=str(script))
        assert result['shape'] == (4, 5)
        assert len(result['frames']) == frames
        torch.testing.assert_close(original, acquisition[0].data)
    script.write_text(
        'from _scale import factor\n'
        'def reconstruct(kdata):\n'
        '    x = kdata.data.real.new_ones((4, 4), requires_grad=True)\n'
        '    (factor * x).sum().backward()\n'
        '    return x.grad\n'
    )
    for factor in (2, 3):
        (tmp_path / '_scale.py').write_text(f'factor = {factor}')
        assert reconstruct(acquisition, script.name, script=str(script))['peaks'] == [factor]
    script.write_text('')
    with pytest.raises(ValueError, match='Define reconstruct'):
        reconstruct(acquisition, script.name, script=str(script))


def test_repeated_rf() -> None:
    """Sharing RF magnitudes must preserve each pulse's phase and autograd inputs."""
    seq = pp.Sequence()
    for phase in [0.0, math.pi / 2]:
        rf = pp.make_block_pulse(math.pi / 2, duration=1e-3, phase_offset=phase, use='excitation')
        rf.signal.requires_grad_()
        seq.add_block(rf)
    data = inspect(seq, [[], []])
    assert len(data['shapes']) == 1
    trace = probe(seq, seq.timing(), [0, 0, 0], 0, 1e9, 1e9)
    # The second pulse rotates about y, so the first +y magnetization remains.
    np.testing.assert_allclose(trace[-1][1:], [0, 1, 0], atol=1e-6)


def test_failed_script(tmp_path: Path) -> None:
    """Errors leave the public MR1 class unchanged."""
    script = tmp_path / 'fail.py'
    script.write_text('raise RuntimeError("load failed")', encoding='utf-8')
    init = pp.Block.__init__
    with pytest.raises(RuntimeError, match='load failed'):
        load(script)
    assert pp.Block.__init__ is init


def test_delay_only() -> None:
    """A sequence with no excitation remains at equilibrium."""
    seq = pp.Sequence()
    seq.add_block(pp.make_delay(0.01))
    trace = probe(seq, seq.timing(), [0, 0, 0], 42, 1000, 80)
    assert trace[-1] == [10, 0, 0, 1]


def test_rotated_step() -> None:
    """The displayed physical axis preserves both sides of a gradient jump."""
    seq = pp.Sequence()
    grad = pp.make_trapezoid('x', flat_area=10, flat_time=1e-3)
    grad.rise_time.zero_()
    grad.fall_time.zero_()
    seq.add_block(grad, pp.make_rotation(phi=math.pi / 2))
    t, values = np.asarray(inspect(seq, [[]])['blocks'][0]['waves']['Gy']).T
    np.testing.assert_allclose(t, [0, 0, 1, 1])
    assert abs(values[1]) > 0
    np.testing.assert_allclose(values, [0, values[1], values[1], 0])


def test_nonfinite_gradient() -> None:
    """Keep diagnostics available when a waveform cannot be plotted."""
    seq = pp.Sequence()
    grad = pp.make_trapezoid('x', flat_area=10, flat_time=1e-3)
    grad.amplitude.fill_(float('nan'))
    seq.add_block(grad)
    data = inspect(seq, [[]])
    assert data['issues']
    assert not data['blocks'][0]['waves']


def test_rotated_support() -> None:
    """A shorter gradient must not ramp to zero across the other channel's tail."""
    seq = pp.Sequence()
    seq.add_block(
        pp.make_extended_trapezoid('x', [0, 1000], [0, 0.001]),
        pp.make_extended_trapezoid('y', [0, 1000, 0], [0, 0.0015, 0.002]),
        pp.make_rotation(phi=0.0),
    )
    wave = inspect(seq, [[]])['blocks'][0]['waves']['Gx']
    assert [t for t, _ in wave] == [0, 1, 1, 1.5, 2]
    assert [v > 0 for t, v in wave if t == 1] == [True, False]
    assert all(v == 0 for t, v in wave if t > 1)


def test_state_inspector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first 18° pulse rotates equilibrium into a measured transverse state."""
    settings = {'xyz': [0, 0, 0], 'offset': 0, 't1': 1000, 't2': 80}
    request = {'kind': 'states', 'layer': 1, 'version': 3, 'settings': settings}
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps(request)))
    monkeypatch.chdir(Path(__file__).parent)
    stream = io.StringIO()
    main(Path(__file__).with_name('radial.py'), stream, Path(__file__).parent)
    reply = json.loads(stream.getvalue().splitlines()[-1])
    assert reply['version'] == 3
    z, f = reply['result']['states']
    assert z['magnitude'] == pytest.approx(math.cos(math.radians(18)))
    assert f['magnitude'] == pytest.approx(math.sin(math.radians(18)))
    assert f['measured'] and f['parents'][0]['id'] == 0
