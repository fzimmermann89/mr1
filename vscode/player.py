"""Run a trusted sequence and serve edits and interactive requests over JSON lines."""

import base64
import contextlib
import io
import json
import os
import runpy
import sys
import traceback
from itertools import chain
from pathlib import Path
from typing import TextIO
from unittest.mock import patch
from weakref import WeakKeyDictionary

import mr1_player_reco as reco
import numpy as np
import torch
from mr1_player_states import StateProbe
from mr2.data import KData, KTrajectory

import mr1
from mr1.model import spin_trace
from mr1.seq import Block, Sequence
from mr1.seq.analysis import effective_system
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

    with (
        patch.object(Block, '__init__', trace),
        reco.script_imports(path.parent),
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
    # Share a time grid across axes, keeping both sides of any step.
    grids = iter(corners.values())
    times, _ = next(grids)
    for t, _ in grids:
        if np.array_equal(times, t):
            continue
        grid = np.union1d(times, t)
        counts = [np.searchsorted(x, grid, side='right') - np.searchsorted(x, grid) for x in (times, t)]
        times = np.repeat(grid, np.maximum(*counts))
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
            phase = float(rf.carrier(seq.larmor_frequency)[1])
            if np.isfinite(phase):
                info['rf_phase_deg'] = round(float(np.degrees(phase)) % 360, 5)
        if block.adc is not None:
            phase = float(block.adc.offsets(seq.larmor_frequency)[1])
            if np.isfinite(phase):
                info['adc_phase_deg'] = round(float(np.degrees(phase)) % 360, 5)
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
            'gamma_hz_t': gamma,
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


def probe(seq: Sequence, timing: Timing, xyz: list[float], offset: float, t1: float, t2: float) -> list:
    """Sample the display grid plus every ADC sample, block boundary and RF center."""
    times = torch.cat(
        (
            torch.linspace(0, float(timing.duration.sum()), 10001, dtype=torch.float64),
            timing.start,
            seq.adc_times().samples,
        )
    )
    trace = spin_trace(
        seq, times, position=tuple(v / 1000 for v in xyz), offset=offset, t1=t1 / 1000, t2=t2 / 1000, timing=timing
    )
    trace[:, 0] *= 1000
    return trace.numpy().round(9).tolist()


def png(values: np.ndarray) -> str:
    """Encode a normalized magnitude image."""
    from PIL import Image

    if not np.isfinite(values).all():
        raise ValueError('Non-finite simulation result.')
    stream = io.BytesIO()
    Image.fromarray((values / (values.max() or 1) * 255).astype('uint8')).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode()


SIMULATIONS = {
    'geometric': 'Geometric',
    'uniform': 'Uniform disc',
    'resolution': 'Line pairs',
    'diffusion': 'Diffusion',
    'flow': 'Through-plane flow',
    'motion': 'Translation',
    'fields': 'B₀ and B₁',
    'brainweb': 'BrainWeb (local)',
}


def acquire(seq: Sequence, simulation: str = 'geometric', script: Path | None = None) -> tuple[KData, torch.Tensor]:
    """Run one editable acquisition and retain the reference map for display."""
    if seq.fov is None:
        raise ValueError('Set the FOV definition in metres before simulating.')
    if script is None:
        if simulation not in SIMULATIONS:
            raise ValueError('Unknown simulation.')
        script = Path(__file__).with_name('simulations') / f'{simulation}.py'
    result = reco.call_script(script, 'simulate', seq.clone())
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError('Return (kdata, reference) from simulate(seq).')
    data, density = result
    if not isinstance(data, KData) or not isinstance(density, torch.Tensor) or density.ndim != 2:
        raise ValueError('Return MR2 KData and a 2D reference tensor.')
    density = density.detach().cpu().abs()
    if data.header.recon_matrix.z != 1:
        raise ValueError('This preview supports 2D acquisitions.')
    # Repeated radial centers must coincide for Voronoi density compensation.
    trajectory = KTrajectory.from_tensor(data.traj.as_tensor().round(decimals=6))
    return KData(data.header, data.data, trajectory), density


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
        output = reco.run(data, method, **(options or {}))
        if not isinstance(output, torch.Tensor):
            output = output.data
    if output.ndim < 2 or not output.numel():
        raise ValueError('Expected an image with at least two dimensions.')
    if method == 'quantitative' and output.numel() != 3 * output.shape[-2] * output.shape[-1]:
        raise ValueError('Select one slice and one series before fitting quantitative maps.')
    frames = output.abs().reshape(-1, *output.shape[-2:])
    if len(frames) > 64:
        raise ValueError('Preview up to 64 image frames.')
    images = frames.detach().cpu().numpy()
    signal = original.data.norm(dim=-4).reshape(-1, *original.data.shape[-2:])[0].cpu().detach().numpy()
    return {
        'method': method,
        'frame_labels': reco.labels(options or {}) if method == 'quantitative' else [],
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


def main(path: Path, output: TextIO, root: Path) -> None:
    """Keep heavy imports warm while rebuilding the sequence and its derived data on each play."""

    def emit(**message):
        print(json.dumps(message, allow_nan=False, separators=(',', ':')), file=output, flush=True)

    torch.set_num_threads(4)
    baseline = set(sys.modules)
    dtype = torch.get_default_dtype()
    for request in chain(({'kind': 'reload'},), map(json.loads, sys.stdin)):
        kind = request['kind']
        if kind == 'reload':
            seq = timing = acquisition = cache_key = state_probe = None
            try:
                # Forget project helpers, including submodules imported by a failed build.
                for name in reco.local_modules(root, baseline):
                    del sys.modules[name]
                os.chdir(path.parent)
                torch.set_default_dtype(dtype)
                seq, sources = load(path)
                with torch.no_grad():
                    seq = seq.to('cpu')
                    emit(
                        kind='sequence',
                        methods=reco.methods(),
                        simulations=SIMULATIONS,
                        imports=list(reco.local_modules(root, baseline).values()),
                        **inspect(seq, sources),
                    )
            except Exception as error:
                seq = None
                traceback.print_exc()
                line = next(
                    (f.lineno for f in reversed(traceback.extract_tb(error.__traceback__)) if f.filename == str(path)),
                    None,
                )
                if isinstance(error, SyntaxError) and error.filename == str(path):
                    line = error.lineno
                emit(
                    kind='failure',
                    imports=list(reco.local_modules(root, baseline).values())
                    + [
                        f.filename
                        for f in traceback.extract_tb(error.__traceback__)
                        if Path(f.filename).is_relative_to(root)
                    ]
                    + ([error.filename] if isinstance(error, SyntaxError) and error.filename else []),
                    line=line - 1 if line else None,
                    error=f'{type(error).__name__}: {error}',
                    detail='\n'.join(traceback.format_exc().splitlines()[-20:]),
                )
            continue

        stage = None
        with torch.no_grad():
            try:
                if seq is None:
                    raise ValueError('Play a sequence first.')
                if kind in ('probe', 'measure') and timing is None:
                    timing = seq.timing()
                if kind == 'probe':
                    emit(kind=kind, id=request.get('id'), trace=probe(seq, timing, **request['settings']))
                elif kind == 'states':
                    settings = request['settings']
                    if state_probe is None or settings != state_probe[0]:
                        state_probe = settings, StateProbe(seq, **settings)
                    emit(
                        kind=kind,
                        id=request.get('id'),
                        version=request.get('version'),
                        result=state_probe[1].layer(request['layer']),
                    )
                elif kind == 'measure':
                    result = measure(timing, **request['interval'])
                    emit(kind=kind, id=request.get('id'), show=request.get('show'), result=result)
                elif kind == 'simulate':
                    stage = 'simulation'
                    simulation = request.get('simulation', 'geometric')
                    script = Path(request['simulationScript']) if request.get('simulationScript') else None
                    key = (
                        simulation,
                        script,
                        tuple((p.name, p.stat().st_mtime_ns) for p in sorted(script.parent.glob('*.py')))
                        if script
                        else (),
                    )
                    cached = key == cache_key
                    if not cached:
                        acquisition = acquire(seq, simulation, script)
                        cache_key = key
                    stage = 'reconstruction'
                    result = reconstruct(
                        acquisition, request.get('method', reco.DIRECT), request.get('options'), request.get('script')
                    )
                    emit(kind=kind, id=request.get('id'), cached=cached, simulation=simulation, **result)
            except Exception as error:
                traceback.print_exc()
                emit(
                    kind=kind,
                    id=request.get('id'),
                    version=request.get('version'),
                    error=str(error),
                    stage=stage,
                    acquired=cache_key[0] if cache_key else None,
                )


if __name__ == '__main__':
    # Do not let bundled examples such as radial.py shadow the user's imports.
    sys.path = [p for p in sys.path if Path(p) != Path(__file__).parent]
    with contextlib.redirect_stdout(sys.stderr):
        entry = Path(sys.argv[1]).absolute()
        main(entry, sys.__stdout__, Path(sys.argv[2]) if len(sys.argv) > 2 else entry.parent)
