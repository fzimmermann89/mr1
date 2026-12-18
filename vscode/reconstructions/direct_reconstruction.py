"""Direct reconstruction of the player's single-coil data."""

from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import IData, KData


def reconstruct(kdata: KData) -> IData:
    """Apply the density-compensated adjoint Fourier transform."""
    recon = DirectReconstruction(kdata, csm=None)
    return recon.to(kdata.data.device)(kdata)
