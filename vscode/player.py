"""Run one trusted sequence and serve interactive requests over JSON lines."""

import base64
import contextlib
import io
import json
import os
import runpy
import sys
import traceback
from pathlib import Path
from typing import TextIO
from unittest.mock import patch
from weakref import WeakKeyDictionary

import mr1_player_reco as reco
import numpy as np
import torch
from mr2.data import KData

import mr1
from mr1.pdg.data import Voxels
from mr1.pdg.lowering import lower
from mr1.pdg.pulses import pulse_rotations
from mr1.seq import Block, Sequence
from mr1.seq.analysis import effective_system
from mr1.seq.rf.profiles import PulseProfile
from mr1.seq.timing import Landmark, Timing


def load(path: Path) -> tuple[Sequence, list]:
    """Associate block identities with their creation site and entry script call."""
    if path.suffix.lower() == '.seq':
        rows = []
        in_blocks = False
        for line, text in enumerate(path.read_text(encoding='utf-8').splitlines()):
            text = text.strip()
            if text.startswith('['):
                in_blocks = text == '[BLOCKS]'
            elif in_blocks and text and not text.startswith('#'):
                rows.append([(str(path), line)])
        seq = Sequence.read(path)
        return seq, rows if len(rows) == len(seq) else [[] for _ in seq]

    sources = WeakKeyDictionary()
    initialize = Block.__init__
    internal = str(Path(mr1.seq.__file__).parent) + os.sep

    def trace(block: Block, *args, **kwargs):
        initialize(block, *args, **kwargs)
        frame = sys._getframe(1)
        sites = []
        while frame:
            name = frame.f_code.co_filename
            if name == str(path):
                sites.insert(0, (name, frame.f_lineno - 1))
                break
            if not sites and name.endswith('.py') and not name.startswith(internal):
                sites.append((name, frame.f_lineno - 1))
            frame = frame.f_back
        sources[block] = sites

    # Scope the hook to construction in this disposable process. The user's
    # script, imports, and __main__ guard run unchanged.
    with (
        patch.object(Block, '__init__', trace),
        patch.object(sys, 'path', [str(path.parent), *sys.path]),
        patch.object(sys, 'argv', [str(path)]),
    ):
        scope = runpy.run_path(str(path), run_name='__main__')
    for key in ('seq', 'sequence'):
        if isinstance(seq := scope.get(key), Sequence):
            return seq, [sources.get(block, []) for block in seq]
    raise ValueError('Define an mr1.seq.Sequence named seq or sequence in this script.')


def gradients(block: Block) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Project native gradient corners onto the physical axes after block rotation."""
    corners = {
        axis: (t.detach().numpy(), v.detach().numpy())
        for axis in ('gx', 'gy', 'gz')
        if (g := getattr(block, axis)) is not None
        for t, v in [g.corners()]
    }
    if not corners or block.rotation is None:
        return corners
    # Other channels can extend beyond a non-zero boundary. Explicitly
    # close the shorter waveform so interpolation cannot invent a ramp.
    duration = float(block.duration)
    for axis, (t, v) in corners.items():
        if t[0] > 0 and v[0] != 0:
            t, v = np.r_[t[0], t], np.r_[0, v]
        if t[-1] < duration and v[-1] != 0:
            t, v = np.r_[t, t[-1]], np.r_[v, 0]
        corners[axis] = t, v
    # Keep coincident knots. Multiple values at the same time encode steps.
    times = np.sort(np.concatenate([t for t, _ in corners.values()]))
    axes = ('gx', 'gy', 'gz')
    logical = np.zeros((3, len(times)))
    for i, axis in enumerate(axes):
        if axis not in corners:
            continue
        t, v = corners[axis]
        logical[i] = np.interp(times, t, v, left=0, right=0)
        # Interpolation returns the last value at a jump. Put the original
        # samples back in order at the start of each run of coincident knots.
        occurrence = np.arange(len(t)) - np.searchsorted(t, t)
        logical[i, np.searchsorted(times, t) + occurrence] = v
    matrix = block.rotation.as_matrix().reshape(3, 3).detach().numpy()
    played = matrix[::-1, ::-1] @ logical  # MR2 uses z, y, x order.
    return {axis: (times, v) for axis, v in zip(axes, played, strict=True) if np.any(v)}


def inspect(seq: Sequence, sources: list) -> dict:
    """Produce block-local waveforms in ms, Hz and mT/m, and global ADC indices."""
    # Keep a complete, sample-addressable preview. Reject oversize scans
    # before building dense arrays rather than silently dropping samples.
    if len(seq) > 50000 or sum(b.adc.num_samples for b in seq if b.adc) > 500000:
        raise ValueError('Preview up to 50,000 blocks and 500,000 samples. Select a shorter run.')
    system = effective_system(seq)
    gamma = system.gamma
    issues = [{'block': e.block, 'message': str(e)} for e in seq.check(interpreter=None)]
    blocks = []
    # Spoiled repetitions commonly share thousands of RF magnitude samples.
    shapes = []
    shape_index = {}
    start = 0.0
    sample = 0
    for block, sites in zip(seq, sources, strict=True):
        waves = {}
        info = {}
        if (rf := block.rf) is not None:
            t = rf.sample_times.detach().numpy()
            values = rf.signal.abs().detach().numpy()
            if not rf.explicit:
                t = np.repeat(np.arange(len(values) + 1) * float(rf.dwell), 2)[1:-1]
                values = np.repeat(values, 2)
            if np.isfinite(values).all() and np.isfinite(t).all() and len(t):
                wave = np.column_stack(((float(rf.delay) + t) * 1000, values)).round(6)
                key = wave.tobytes()
                if key not in shape_index:
                    shape_index[key] = len(shapes)
                    shapes.append(wave.tolist())
                info['shape'] = shape_index[key]
            info['center'] = float(rf.delay + rf.center) * 1000
            if not np.isfinite(info['center']):
                del info['center']
            info['use'] = rf.use
        for name, (t, values) in gradients(block).items():
            if np.isfinite(values).all() and np.isfinite(t).all():
                waves[name.capitalize()] = np.column_stack((t * 1000, values * (1000 / gamma))).round(7).tolist()
        n = block.adc.num_samples if block.adc else 0
        duration = float(block.duration) * 1000
        blocks.append(
            dict(
                start=start,
                duration=duration,
                waves=waves,
                sites=sites,
                first=sample,
                count=n,
                labels=[f'{label.label} {label.value}' for label in block.labels],
                **info,
            )
        )
        start += duration
        sample += n
    if not np.isfinite(start):
        raise ValueError(issues[0]['message'] if issues else 'Non-finite sequence duration.')
    if not start:
        raise ValueError('The sequence has no playable duration.')
    adc = seq.adc_times().samples.detach().numpy() * 1000
    if not np.isfinite(adc).all() or np.any(np.diff(adc) < 0):
        raise ValueError('Check ADC delay and dwell times.')
    points = []
    if len(adc):
        try:
            k = seq.calculate_kspace().k_adc.T.detach().numpy()
            if not np.isfinite(k).all():
                raise ValueError('Non-finite trajectory')
            points = k.round(6).tolist()
        except (ValueError, RuntimeError) as error:
            issues.append({'block': -1, 'message': str(error)})
    return {
        'system': {
            'defaults': seq.system is None,
            'max_grad_mT_m': 1000 * system.max_grad / abs(gamma) if np.isfinite(system.max_grad) else None,
            'max_slew_T_m_s': system.max_slew / abs(gamma) if np.isfinite(system.max_slew) else None,
            'grad_raster_s': system.grad_raster_time,
            'rf_raster_s': system.rf_raster_time,
            'adc_raster_s': system.adc_raster_time,
            'block_raster_s': system.block_duration_raster,
        },
        'shapes': shapes,
        'blocks': blocks,
        'duration': start,
        'adc': adc.tolist(),
        'points': points,
        'issues': issues,
    }


def rotations(seq: Sequence, pos: torch.Tensor, offset: float) -> list[PulseProfile]:
    """Evaluate all shaped pulses together so MR1 reuses repeated shapes."""
    one = torch.ones(1, dtype=pos.dtype)
    zero = torch.zeros_like(one)
    field = one.to(torch.complex128)
    spin = Voxels(
        m0=one,
        r1=zero,
        r2=zero,
        r2dash=zero,
        d=zero,
        b0=offset * one,
        b1=field,
        pos=pos[None],
        coil=field[None],
        nyquist=torch.full_like(pos, torch.inf),
        voxel_shape='point',
    )
    a, b = pulse_rotations(lower(seq), spin)
    # Back to Pulseq sign convention, as in mr1.seq.rf.profile.
    return [PulseProfile(u.conj(), v.conj()) for u, v in zip(a[:, 0], b[:, 0], strict=True)]


@torch.no_grad()
def probe(seq: Sequence, timing: Timing, xyz: list[float], offset: float, t1: float, t2: float) -> list:
    """Single stationary spin in Pulseq convention. Report both sides of each RF center.

    MR1 references the shaped rotation to the center. Between centers free
    precession depends on the difference of the *played* gradient moments.
    """
    if t1 <= 0 or t2 <= 0:
        raise ValueError('Relaxation times must be positive.')
    pos = torch.tensor(xyz[::-1], dtype=torch.float64) / 1000
    pulses = rotations(seq, pos, offset) if timing.rfs else []
    centers = np.array(
        [
            float(start + b.rf.delay + b.rf.center)
            for start, b in zip(timing.start, seq, strict=True)
            if b.rf is not None
        ]
    )
    if not np.isfinite(centers).all() or np.any(np.diff(centers) < 0):
        raise ValueError('Check RF center times before inspecting spins.')
    end = float(timing.duration.sum())
    # Sample regularly for scrubbing, and exactly at ADC and block boundaries.
    times = np.unique(
        np.concatenate(
            (
                np.linspace(0, end, 10001),
                timing.start.detach().numpy(),
                seq.adc_times().samples.detach().numpy(),
                centers,
            )
        )
    )
    cycles = (timing.moments(torch.from_numpy(times)) @ pos).detach().numpy() + offset * times
    result = []
    xy, z = 0j, 1.0
    first = 0
    for pulse, last in zip([*pulses, None], [*np.searchsorted(times, centers), len(times) - 1], strict=True):
        section = slice(first, last + 1)
        dt = (times[section] - times[first]) * 1000
        transverse = xy * np.exp(2j * np.pi * (cycles[section] - cycles[first]) - dt / t2)
        longitudinal = 1 + (z - 1) * np.exp(-dt / t1)
        result.append(np.column_stack((times[section] * 1000, transverse.real, transverse.imag, longitudinal)))
        if pulse is not None:
            mxy, mz = pulse.apply(torch.as_tensor(transverse[-1]), torch.as_tensor(longitudinal[-1]))
            xy, z = complex(mxy), float(mz)
        first = last
    return np.concatenate(result).round(9).tolist()


def png(values: np.ndarray) -> str:
    """Encode a normalized magnitude image."""
    from PIL import Image

    if not np.isfinite(values).all():
        raise ValueError('Non-finite simulation result.')
    stream = io.BytesIO()
    Image.fromarray((values / (values.max() or 1) * 255).astype('uint8')).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode()


def acquire(seq: Sequence, size: int = 64) -> tuple[KData, torch.Tensor]:
    """Simulate once per playback session so solver comparisons use identical k-space."""
    torch.set_num_threads(4)
    if 'FOV' not in seq.definitions:
        raise ValueError('Set the FOV definition in metres before simulating.')
    axis = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    radius = (x / 0.78) ** 2 + (y / 0.92) ** 2
    density = (radius < 1).float() * 0.95
    density[radius < 0.87] = 0.62
    for cx, cy, r, value in [
        (-0.29, -0.23, 0.2, 0.24),
        (0.29, -0.23, 0.2, 1.0),
        (0, 0.29, 0.26, 0.42),
        (0.18, 0.54, 0.07, 0.87),
    ]:
        density[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = value
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m0 = density[None].to(device)
    data = mr1.PDGSignalModel(seq).to(device).kdata(m0, 0.45 + m0, 0.04 + 0.07 * m0)
    if data.header.recon_matrix.z != 1:
        raise ValueError('This preview supports 2D acquisitions.')
    return data, density


def reconstruct(
    acquisition: tuple[KData, torch.Tensor],
    method: str = reco.DIRECT,
    options: dict | None = None,
    script: str | None = None,
) -> dict:
    """Run on a copy so a custom solver cannot modify the next solver's input."""
    original, density = acquisition
    data = original.clone()
    device = data.data.device
    if script:
        output = reco.custom(Path(script), data)
    else:
        output = reco.run(data, method, **(options or {})).data
    if output.ndim < 2 or not output.numel():
        raise ValueError('Expected an image with at least two dimensions.')
    frames = output.abs().reshape(-1, *output.shape[-2:])
    if len(frames) > 64:
        raise ValueError('Preview up to 64 image frames.')
    images = frames.detach().cpu().numpy()
    signal = original.data.abs().reshape(-1, *original.data.shape[-2:])[0].cpu().detach().numpy()
    return {
        'method': method,
        'frame_labels': reco.parameters(method, options or {}).map_labels if method == 'quantitative' else [],
        'options': options or {},
        'frames': [png(frame) for frame in images],
        'peaks': images.max(axis=(1, 2)).tolist(),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'phantom': png(density.detach().numpy()),
        'kspace': png(np.log1p(1000 * signal / (signal.max() or 1))),
        'shape': images.shape[-2:],
        'readouts': signal.shape,
    }


def measure(
    timing: Timing,
    *,
    times_ms: list[float] | None = None,
    first: int = 0,
    last: int = 0,
    from_event: Landmark = 'start',
    to_event: Landmark = 'start',
) -> dict:
    """Integrate physical gradients between markers, independent of RF coherence changes."""
    if times_ms is None:
        times = torch.stack([timing.at(first, from_event), timing.at(last, to_event)])
    else:
        times = torch.tensor(times_ms, dtype=torch.float64) / 1000
    if not torch.isfinite(times).all():
        raise ValueError('Choose finite marker times.')
    start, end = (times * 1000).tolist()
    area = timing.moments(times).diff(dim=0)[0]
    moment = timing.moments(times, first=True).diff(dim=0)[0] - times[0] * area
    if not torch.isfinite(area).all() or not torch.isfinite(moment).all():
        raise ValueError('Check the sequence for non-finite gradients before measuring moments.')
    return {
        'from_ms': start,
        'to_ms': end,
        'interval_ms': end - start,
        'm0_xyz_per_m': area.flip(0).tolist(),
        'm1_xyz_ms_per_m': (moment.flip(0) * 1000).tolist(),
    }


def main(path: Path, output: TextIO) -> None:
    """Keep the original sequence alive for probes and recon without rerunning user code."""

    def emit(**message):
        print(json.dumps(message, allow_nan=False, separators=(',', ':')), file=output, flush=True)

    torch.set_num_threads(4)
    seq, sources = load(path)
    with torch.no_grad():
        seq = seq.to('cpu')
        emit(kind='sequence', methods=reco.methods(), reco_hint=reco.registry()[1], **inspect(seq, sources))
        acquisition = None
        timing = None
        for line in sys.stdin:
            request = json.loads(line)
            kind = request['kind']
            try:
                if kind in ('probe', 'measure') and timing is None:
                    timing = seq.timing()
                if kind == 'probe':
                    emit(kind=kind, id=request.get('id'), trace=probe(seq, timing, **request['settings']))
                elif kind == 'measure':
                    result = measure(timing, **request['interval'])
                    emit(kind=kind, id=request.get('id'), show=request.get('show'), result=result)
                elif kind == 'simulate':
                    cached = acquisition is not None
                    if not cached:
                        acquisition = acquire(seq)
                    result = reconstruct(
                        acquisition, request.get('method', reco.DIRECT), request.get('options'), request.get('script')
                    )
                    emit(kind=kind, id=request.get('id'), cached=cached, **result)
            except Exception as error:
                traceback.print_exc()
                emit(kind=kind, id=request.get('id'), error=str(error))


if __name__ == '__main__':
    with contextlib.redirect_stdout(sys.stderr):
        entry = Path(sys.argv[1]).absolute()
        try:
            main(entry, sys.__stdout__)
        except Exception as error:
            traceback.print_exc()
            line = next(
                (f.lineno for f in reversed(traceback.extract_tb(error.__traceback__)) if f.filename == str(entry)),
                None,
            )
            if isinstance(error, SyntaxError) and error.filename == str(entry):
                line = error.lineno
            failure = {
                'kind': 'failure',
                'line': line - 1 if line else None,
                'error': f'{type(error).__name__}: {error}',
            }
            print(json.dumps(failure), file=sys.__stdout__, flush=True)
            sys.exit(1)
