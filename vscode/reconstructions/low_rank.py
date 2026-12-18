"""Joint low-rank reconstruction of a series of images."""

from mr2.data import IData, KData


def reconstruct(
    kdata: KData,
    *,
    series_dim: int = 0,
    iterations: int = 60,
    regularization: float = 0.02,
    mode: str = 'global',
    patch_size: int = 8,
    stride: int = 0,
) -> IData:
    """Apply a nuclear norm penalty globally or in local patches."""
    if not 0 <= series_dim < kdata.data.ndim - 4 or kdata.data.shape[series_dim] < 2:
        raise ValueError('Select a series axis with at least two frames, echoes or contrasts.')
    from mr2.algorithms.reconstruction import LowRankReconstruction

    recon = LowRankReconstruction(
        kdata,
        csm=None,
        series_dim=series_dim,
        max_iterations=iterations,
        patch_size=(patch_size, patch_size) if mode == 'local' else None,
        stride=(stride or patch_size,) * 2 if mode == 'local' else None,
        regularization_weight=regularization,
    ).to(kdata.data.device)
    scale = recon.direct_reconstruction(kdata).data.abs().quantile(0.99)
    recon.regularization_weight *= float(scale)
    return recon(kdata)
