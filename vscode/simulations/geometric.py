"""Single-coil geometric phantom with density-dependent relaxation."""

import torch
from mr2.data import KData

import mr1


def simulate(seq: mr1.seq.Sequence) -> tuple[KData, torch.Tensor]:
    """Simulate single-coil data and return the reference density."""
    size = 64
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
    return data, density
