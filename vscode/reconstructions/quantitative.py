"""Fit relaxation maps to a series of single-coil images."""

import torch
from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import KData
from mr2.operators.models import MOLLI, InversionRecovery, MonoExponentialDecay, SaturationRecovery


def reconstruct(
    kdata: KData, *, signal_model: str = 't2', times_ms: str = '', series_dim: int = 0, matching: str = 'magnitude'
) -> torch.Tensor:
    """Return relaxation time in ms, amplitude and relative residual in that order."""
    if not 0 <= series_dim < kdata.data.ndim - 4 or kdata.data.shape[series_dim] < 2:
        raise ValueError('Select a series axis with at least two frames, echoes or contrasts.')
    count = kdata.data.shape[series_dim]
    decay = signal_model in ('t2', 't2star')
    if times_ms.strip():
        times = kdata.data.real.new_tensor([float(t) for t in times_ms.split(',')]) / 1000
    else:
        if signal_model == 'saturation':
            raise ValueError('Enter saturation times in ms.')
        header_times = kdata.header.te if decay else kdata.header.ti
        if header_times is None:
            raise ValueError('Enter acquisition times in ms.')
        times = torch.as_tensor(header_times).to(kdata.data.real).flatten()
    if times.numel() != count or not times.isfinite().all() or times.min() < 0 or times.unique().numel() < 2:
        raise ValueError(f'Provide {count} acquisition times in ms, in frame order.')

    grid = (
        torch.linspace(5, 500, 512, device=times.device)
        if decay
        else torch.linspace(100, 4000, 512, device=times.device)
    )
    unit = torch.ones_like(grid)
    if signal_model == 'molli':
        (curves,) = MOLLI(times)(unit, 1.5 * unit, grid / 1000)
    else:
        model = {
            'inversion': InversionRecovery,
            'saturation': SaturationRecovery,
            't2': MonoExponentialDecay,
            't2star': MonoExponentialDecay,
        }[signal_model]
        (curves,) = model(times)(unit, grid / 1000)

    recon = DirectReconstruction(kdata, csm=None).to(times.device)
    images = recon(kdata).data.movedim(series_dim, 0)
    signals = images.flatten(1)
    if matching == 'magnitude':
        curves, signals = curves.abs(), signals.abs()
    # Correlate unit-norm atoms, then solve for amplitude in the original units.
    atoms = torch.nn.functional.normalize(curves, dim=0).to(signals)
    best = (atoms.T @ signals).abs().argmax(dim=0)
    fit = curves[:, best]
    amplitude = (fit * signals).sum(0) / fit.square().sum(0).clamp_min(1e-12)
    norm = signals.norm(dim=0)
    residual = (signals - fit * amplitude).norm(dim=0) / norm.clamp_min(1e-12)
    maps = torch.stack((grid[best], amplitude.abs(), residual))
    return torch.where(norm > 0, maps, 0).reshape(3, *images.shape[1:])
