"""Iterative SENSE with Tikhonov regularization."""

from mr2.algorithms.reconstruction import RegularizedIterativeSENSEReconstruction
from mr2.data import DcfData, IData, KData


def reconstruct(
    kdata: KData, *, iterations: int = 10, regularization: float = 0.01, dcf: str = 'voronoi', dcf_iterations: int = 10
) -> IData:
    """Solve the regularized normal equations with conjugate gradients."""
    weights = (
        DcfData.from_traj_pipe(kdata.traj, kdata.header.encoding_matrix, dcf_iterations) if dcf == 'pipe' else None
    )
    recon = RegularizedIterativeSENSEReconstruction(
        kdata, csm=None, dcf=weights, n_iterations=iterations, regularization_weight=regularization
    )
    return recon.to(kdata.data.device)(kdata)
