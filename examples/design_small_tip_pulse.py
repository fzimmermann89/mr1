"""Design a single-channel, small-tip 1D excitation profile with PyTorch least squares."""

import math

import torch

from mr1.seq import make_arbitrary_rf


def main() -> None:
    """Fit a 10-degree passband and check the exported RF envelope by direct spin rotation."""
    dwell = 10e-6
    samples = 256
    frequency = torch.linspace(-4000, 4000, 801, dtype=torch.float64)
    t = (torch.arange(samples, dtype=frequency.dtype) + 0.5 - samples / 2) * dwell
    encoding = torch.exp(2j * math.pi * frequency[:, None] * t)
    passband = frequency.abs() <= 500
    stopband = frequency.abs() >= 900
    fit = passband | stopband
    # Fit rotation per dwell (rad). Ridge regularization limits large RF samples.
    matrix = torch.cat((encoding[fit], 0.5 * torch.eye(samples, dtype=encoding.dtype)))
    target = torch.cat((math.radians(10) * passband[fit].double(), frequency.new_zeros(samples)))
    rotation = torch.linalg.lstsq(matrix, target.to(matrix.dtype)).solution
    rf = make_arbitrary_rf(rotation, math.radians(10), dwell=dwell, use='excitation')
    # Exact piecewise-constant Bloch rotations, neglecting relaxation during the pulse.
    z = torch.ones_like(frequency)
    magnetization = torch.stack((0 * z, 0 * z, z), dim=-1)
    for amplitude in rf.signal:
        field = torch.stack((amplitude.real * z, amplitude.imag * z, frequency), dim=-1)
        norm = field.norm(dim=-1, keepdim=True)
        axis = field / norm.clamp_min(1e-30)
        angle = 2 * math.pi * dwell * norm
        projection = (axis * magnetization).sum(dim=-1, keepdim=True)
        magnetization = (
            magnetization * angle.cos()
            + torch.linalg.cross(axis, magnetization) * angle.sin()
            + axis * projection * (1 - angle.cos())
        )
    flip = torch.rad2deg(torch.atan2(magnetization[:, :2].norm(dim=-1), magnetization[:, 2]))
    print(
        f'Passband {flip[passband].min():.2f}–{flip[passband].max():.2f} degrees, '
        f'peak stopband {flip[stopband].max():.2f} degrees, peak RF {rf.signal.abs().max():.2f} Hz'
    )


if __name__ == '__main__':
    main()
