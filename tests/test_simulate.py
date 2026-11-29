import MRzeroCore as mr0  # noqa: N813
import torch
from mr2.algorithms.reconstruction import DirectReconstruction

from examples.sequences.radial_flash import radial_flash
from mr1.simulate import simulate


def disk_phantom(n: int, fov: float) -> mr0.VoxelGridPhantom:
    """Get a single-slice disk of one tissue."""
    x = torch.linspace(-1, 1, n)
    disk = ((x[:, None] ** 2 + x[None, :] ** 2) < 0.5).float()[..., None]
    voxel = fov / n * 1000  # mm
    affine = torch.tensor(
        [[voxel, 0, 0, -n // 2 * voxel], [0, voxel, 0, -n // 2 * voxel], [0, 0, 8.0, 0], [0, 0, 0, 1]]
    )
    ones = torch.ones(1, n, n, 1)
    return mr0.VoxelGridPhantom(
        PD=disk, T1=disk, T2=0.1 * disk, T2dash=0.05 * disk, D=0 * disk, B0=0 * disk, B1=ones, coil_sens=ones,
        affine=affine,
    )  # fmt: skip


def test_simulate_radial_flash() -> None:
    n, fov = 32, 0.2
    seq = radial_flash(n_readout=n, n_spokes=51, fov=fov, n_dummy_excitations=5)
    kdata = simulate(seq, disk_phantom(n, fov))
    assert kdata.data.shape[-2:] == (51, 2 * n)  # spokes, oversampled readout

    image = DirectReconstruction(kdata, csm=None)(kdata).data.abs().squeeze()
    assert image.shape == (n, n)
    center, corner = image[n // 2 - 4 : n // 2 + 4, n // 2 - 4 : n // 2 + 4], image[:4, :4]
    assert center.mean() > 5 * corner.mean()
