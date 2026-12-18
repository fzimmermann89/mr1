"""Total variation regularization over the two image axes."""

from mr2.algorithms.reconstruction import TotalVariationRegularizedReconstruction
from mr2.data import IData, KData


def reconstruct(kdata: KData, *, iterations: int = 60, regularization: float = 0.005) -> IData:
    """Penalize spatial differences while fitting the measured signal."""
    recon = TotalVariationRegularizedReconstruction(
        kdata, csm=None, regularization_dim=(-2, -1), regularization_weight=regularization, max_iterations=iterations
    )
    return recon.to(kdata.data.device)(kdata)
