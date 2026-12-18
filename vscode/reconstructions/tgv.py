"""Second-order total generalized variation in 2D."""

import torch
from mr2.algorithms.optimizers import cg, pdhg
from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import IData, KData
from mr2.operators import FiniteDifferenceOp, IdentityOp, LinearOperatorMatrix, SymmetrizedGradientOp, ZeroOp
from mr2.operators.functionals import L2NormSquared, L21Norm


def reconstruct(
    kdata: KData, *, iterations: int = 60, regularization: float = 0.005, second_order_ratio: float = 2.0
) -> IData:
    """Estimate the image and a smooth vector field approximating its gradient."""
    encoding = DirectReconstruction(kdata, csm=None).to(kdata.data.device).fourier_op
    (initial,) = cg(encoding.gram, encoding.H(kdata.data)[0], max_iterations=5)
    grad = FiniteDifferenceOp((-2, -1), mode='forward')
    sym = SymmetrizedGradientOp((-2, -1), mode='backward')
    operator = LinearOperatorMatrix(((encoding, ZeroOp()), (grad, -IdentityOp()), (ZeroOp(), sym)))
    weight = regularization * initial.abs().quantile(0.99)
    first = L21Norm(group_dim=0, weight=weight)
    second = L21Norm(group_dim=(0, 1), weight=second_order_ratio * weight)
    # Bound the finite difference and identity terms separately from the encoding.
    step = 0.95 / (encoding.operator_norm(torch.randn_like(initial), dim=None).amax().square() + 18).sqrt()
    image, _ = pdhg(
        f=L2NormSquared(target=kdata.data) | first | second,
        g=None,
        operator=operator.to(kdata.data.device),
        primal_stepsize=step,
        dual_stepsize=step,
        initial_values=(initial, torch.zeros_like(grad(initial)[0])),
        max_iterations=iterations,
    )
    return IData.from_tensor_and_kheader(image, kdata.header)
