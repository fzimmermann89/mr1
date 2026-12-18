"""GRAPPA for Cartesian acquisitions with embedded calibration lines."""

import torch
from mr2.algorithms.reconstruction import GrappaReconstruction
from mr2.data import IData, KData, KTrajectory


def reconstruct(kdata: KData, *, kernel_radius: int = 2, regularization: float = 0.01) -> IData:
    """Fit a 2D interpolation kernel from the fully sampled center."""
    trajectory = kdata.traj.as_tensor()
    # The bipolar FLASH example samples twice per grid interval. Keep the integer lattice.
    if torch.allclose(trajectory[2].diff().abs(), trajectory[2].new_tensor(0.5), atol=1e-4):
        trajectory = trajectory[..., ::2]
        samples = kdata.data[..., ::2]
    else:
        samples = kdata.data
    if not torch.allclose(trajectory, trajectory.round(), atol=1e-4, rtol=0):
        raise ValueError('GRAPPA needs Cartesian sampling with central calibration lines.')
    # Opposite readout directions can include opposite endpoints of the periodic grid.
    grid = trajectory.round()
    size = kdata.header.encoding_matrix.x
    grid[2][grid[2] == size / 2] = -size / 2
    kdata = KData(kdata.header, samples, KTrajectory.from_tensor(grid))
    width = 2 * kernel_radius + 1
    recon = GrappaReconstruction(kdata, kdata.acs(), (1, width, width), regularization=regularization, csm=None)
    return recon(kdata)
