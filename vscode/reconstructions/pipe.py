"""Direct reconstruction with iterative Pipe–Menon density compensation."""

from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import DcfData, IData, KData


def reconstruct(kdata: KData, *, dcf_iterations: int = 10) -> IData:
    """Apply the adjoint with iterative density weights."""
    weights = DcfData.from_traj_pipe(kdata.traj, kdata.header.encoding_matrix, dcf_iterations)
    recon = DirectReconstruction(kdata, csm=None, dcf=weights)
    return recon.to(kdata.data.device)(kdata)
