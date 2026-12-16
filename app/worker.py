"""One disposable local process per inspection or simulation."""

import base64
import io
import json
import runpy
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

import mr1
from mr1.seq import Block, Sequence
from mr1.seq.analysis import effective_system
from mr1.seq.pulseq import format_sequence


def load(path: Path) -> Sequence:
    """Load a text sequence or run a trusted workspace entry point."""
    if path.suffix == '.py':
        # Only accept a written export if the script created or replaced it.
        staged = {p: p.stat().st_mtime_ns for p in path.parent.glob('*.seq')}
        sys.path.insert(0, str(path.parent.resolve()))
        scope = runpy.run_path(str(path), run_name='__main__')
        for name in ('seq', 'sequence'):
            if isinstance(scope.get(name), Sequence):
                return scope[name]
        outputs = [p for p in path.parent.glob('*.seq') if staged.get(p) != p.stat().st_mtime_ns]
        if len(outputs) != 1:
            raise ValueError('Define an mr1.seq.Sequence named seq or sequence, or write a single .seq file.')
        path = outputs[0]
    return Sequence.read(path)


def gradients(block: Block) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Project native gradient corners onto the physical axes after block rotation."""
    corners = {
        axis: (t.numpy(), v.numpy())
        for axis in ('gx', 'gy', 'gz')
        if (g := getattr(block, axis)) is not None
        for t, v in [g.corners()]
    }
    if not corners or block.rotation is None:
        return corners
    # At a step the same time has two distinct values. Keep both sides when
    # merging the channel grids, then rotate the synchronized corner vectors.
    grid = np.unique(np.concatenate([t for t, _ in corners.values()]))
    edges = np.unique(np.concatenate([t[:-1][np.diff(t) == 0] for t, _ in corners.values()]))
    times = np.sort(np.concatenate((grid, edges)))
    axes = ('gx', 'gy', 'gz')
    logical = np.zeros((3, len(times)))
    for i, axis in enumerate(axes):
        if axis not in corners:
            continue
        t, v = corners[axis]
        logical[i] = np.interp(times, t, v, left=0, right=0)
        # Interpolation at duplicate knots gives the right-hand value.
        jumps = np.flatnonzero(np.diff(t) == 0)
        logical[i, np.searchsorted(times, t[jumps])] = v[jumps]
    matrix = block.rotation.as_matrix().reshape(3, 3).numpy()
    played = matrix[::-1, ::-1] @ logical  # MR2 uses z, y, x order.
    return {axis: (times, v) for axis, v in zip(axes, played, strict=True) if np.any(v)}


@torch.no_grad()
def inspect_sequence(seq: Sequence, path: Path) -> dict:
    """Return MR1 block indices, waveform vertices and ADC positions in physical units."""
    if not seq:
        raise ValueError('The sequence has no blocks.')
    seq = seq.to('cpu')
    errors = seq.check(interpreter=None)
    gamma = effective_system(seq).gamma
    waves: dict[str, list] = {axis: [] for axis in ('rf', 'gx', 'gy', 'gz')}
    notes = []
    blocks = []
    time = 0.0
    for number, block in enumerate(seq):
        duration = float(block.duration)
        events = []
        stats = {}
        if (rf := block.rf) is not None:
            events.append('rf')
            start = time + float(rf.delay)
            samples = rf.signal.abs().numpy()
            t = rf.sample_times.numpy()
            if not rf.explicit:
                t = np.repeat(np.arange(len(samples) + 1) * float(rf.dwell), 2)[1:-1]
                samples = np.repeat(samples, 2)
            if len(t) and np.isfinite(samples).all() and np.isfinite(t).all():
                waves['rf'].append(
                    np.column_stack(((start + np.r_[t[0], t, float(rf.duration)]) * 1000, np.r_[0, samples, 0]))
                )
            else:
                notes.append(f'Block {number}: omitted non-finite RF waveform.')
        for axis, (times, values) in gradients(block).items():
            events.append(axis)
            if not np.isfinite(times).all() or not np.isfinite(values).all():
                notes.append(f'Block {number}: omitted non-finite {axis} waveform.')
                continue
            values = values.astype(np.float64)
            dt = np.diff(times)
            dv = np.diff(values)
            slope = np.divide(dv, dt, out=np.zeros_like(dt), where=dt > 0)
            stats[axis] = [
                float(np.max(np.abs(values))) * 1000 / abs(gamma),
                None if np.any((dt == 0) & (dv != 0)) else float(np.max(np.abs(slope), initial=0)) / abs(gamma),
            ]
            waves[axis].append(np.column_stack(((time + times) * 1000, values * (1000 / gamma))))
        if (adc := block.adc) is not None:
            events.append('adc')
        blocks.append(
            {
                'number': number,
                'stats': stats,
                'start': time * 1000,
                'duration': duration * 1000,
                'events': events,
                'samples': adc.num_samples if adc else 0,
                'dwell': float(adc.dwell) * 1e6 if adc else None,
                'labels': [f'{label.label} {label.operation} {label.value}' for label in block.labels],
            }
        )
        time += duration
    if time <= 0:
        raise ValueError('The sequence must have positive duration.')
    adc_times = seq.adc_times().samples
    trajectory = []
    if len(adc_times):
        try:
            points = seq.calculate_kspace().k_adc.T.numpy()
            if not np.isfinite(points).all():
                raise ValueError('Non-finite ADC coordinates.')
            trajectory = points.round(6).tolist()
        except (ValueError, RuntimeError) as exc:
            notes.append(f'Trajectory unavailable: {exc}')
    source = None
    if path.suffix == '.seq':
        source = path.read_text(encoding='utf-8')
    elif not errors:
        try:
            source = format_sequence(seq)
        except ValueError as exc:
            notes.append(f'Pulseq export unavailable: {exc}')
    return {
        'blocks': blocks,
        'timing': {
            key: float(seq.definitions[key]) * 1000
            for key in ('TE', 'TR')
            if key in seq.definitions
            and isinstance(seq.definitions[key], (float, int))
            and np.isfinite(seq.definitions[key])
        },
        'waves': [np.concatenate(parts).round(8).tolist() if parts else [] for parts in waves.values()],
        'adc': (adc_times.numpy() * 1000).round(8).tolist(),
        'trajectory': trajectory,
        'duration': time * 1000,
        'issues': [vars(e) for e in errors],
        'notes': notes,
        'source': source,
    }


def png(values: np.ndarray) -> str:
    """Encode a normalized magnitude image."""
    from PIL import Image

    if not np.isfinite(values).all():
        raise ValueError('Non-finite simulation result.')
    stream = io.BytesIO()
    Image.fromarray((values / (values.max() or 1) * 255).astype('uint8')).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode()


def simulate(path: Path, size: int) -> dict:
    """Simulate a single-slice phantom and reconstruct with MR2's trajectory DCF."""
    import mr2

    torch.set_num_threads(4)
    seq = mr1.seq.Sequence.read(path)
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
    with torch.no_grad(), warnings.catch_warnings():
        # The library records a noise-only acquisition before excitation.
        if any(label.label == 'NOISE' and label.value for block in seq for label in block.labels):
            warnings.filterwarnings('ignore', message=r'1 ADC block\(s\) at or before the first RF pulse are dropped$')
        warnings.filterwarnings('ignore', message='TensorFloat32 tensor cores for float32 matrix multiplication.*')
        warnings.filterwarnings('ignore', message="Can't initialize NVML")
        data = mr1.PDGSignalModel(seq).to(device).kdata(m0, 0.45 + m0, 0.04 + 0.07 * m0)
        if data.data.shape[:-2].numel() != 1:
            raise ValueError('This preview supports one 2D acquisition.')
        recon = mr2.algorithms.reconstruction.DirectReconstruction(data, csm=None).to(device)(data)
        magnitude = recon.data.abs()
        if magnitude.shape[:-2].numel() != 1:
            raise ValueError('Expected a single reconstructed slice.')
        image = magnitude.flatten(0, -3)[0].cpu().numpy()
        signal = data.data.abs().flatten(0, -3)[0].cpu().numpy()
    return {
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'phantom': png(density.numpy()),
        'kspace': png(np.log1p(1000 * signal / (signal.max() or 1))),
        'image': png(image),
        'shape': image.shape,
        'readouts': signal.shape,
    }


if __name__ == '__main__':
    entry = Path(sys.argv[1]).resolve()
    size = int(sys.argv[2])
    output = Path(sys.argv[3])
    result = simulate(entry, size) if size else inspect_sequence(load(entry), entry)
    output.write_text(json.dumps(result, allow_nan=False, default=lambda value: value.item()), encoding='utf-8')
