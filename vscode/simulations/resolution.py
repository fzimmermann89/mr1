"""Line pairs with a range of spacings."""

import torch
from mr2.data import KData

import mr1


def simulate(seq: mr1.seq.Sequence) -> tuple[KData, torch.Tensor]:
    """Simulate single-coil data and return the reference density."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    axis = torch.linspace(-1, 1, 64, device=device)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    m0 = (x.square() + y.square() < 0.75).float()
    period = torch.where(y < 0, 4, 8)
    m0 *= torch.floor((x + 1) * 32) % period < period / 2
    model = mr1.PDGSignalModel(seq)
    return model.to(device).kdata(m0[None], m0.new_tensor(1.0), m0.new_tensor(0.08)), m0
