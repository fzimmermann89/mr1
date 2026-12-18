"""Reconstruct with a sparse Daubechies wavelet prior."""

from mr2.algorithms.optimizers import cg, pdhg
from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import IData, KData
from mr2.operators import WaveletOp, ZeroPadOp
from mr2.operators.functionals import L1Norm, L2NormSquared


def reconstruct(kdata: KData, *, iterations: int = 60, regularization: float = 0.005) -> IData:
    """Fit the signal while minimizing the L1 norm of the wavelet coefficients."""
    encoding = DirectReconstruction(kdata, csm=None).to(kdata.data.device).fourier_op
    (initial,) = cg(encoding.gram, encoding.H(kdata.data)[0], max_iterations=5)
    shape = initial.shape[-2:]
    even = tuple(n + n % 2 for n in shape)
    wavelet = WaveletOp(even, (-2, -1), wavelet_name='db2') @ ZeroPadOp((-2, -1), shape, even)
    weight = regularization * initial.abs().quantile(0.99)
    (image,) = pdhg(
        f=L2NormSquared(target=kdata.data) | L1Norm(weight=weight),
        g=None,
        operator=encoding % wavelet.to(kdata.data.device),
        initial_values=(initial,),
        max_iterations=iterations,
    )
    return IData.from_tensor_and_kheader(image, kdata.header)
