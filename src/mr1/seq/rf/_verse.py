"""VERSE: a pulse designed for a constant gradient, reshaped for a time-varying one."""

from __future__ import annotations

import torch


def _spline(values: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Evaluate the not-a-knot cubic spline through ``values`` at the knots ``0.5, 1.5, ...``, extrapolated.

    Parameters
    ----------
    values
        Values at the knots `(n,)`, real or complex; at least 4.
    query
        Positions `(m,)` in units of the knot spacing.

    Returns
    -------
        The spline at `query` `(m,)`.
    """
    n = len(values)
    if n < 4:
        raise ValueError('The spline needs at least 4 samples')
    dtype = values.dtype if values.is_complex() else torch.float64
    values = values.to(dtype)
    # Second derivatives m: m[i-1] + 4 m[i] + m[i+1] = 6 (y[i+1] - 2 y[i] + y[i-1]) inside, and a
    # continuous third derivative at the second and the second-to-last knot (not-a-knot).
    system = torch.zeros(n, n, dtype=torch.float64, device=values.device)
    inner = torch.arange(1, n - 1, device=values.device)
    system[inner, inner - 1], system[inner, inner], system[inner, inner + 1] = 1.0, 4.0, 1.0
    system[0, :3] = torch.tensor([1.0, -2.0, 1.0], dtype=torch.float64)
    system[-1, -3:] = torch.tensor([1.0, -2.0, 1.0], dtype=torch.float64)
    rhs = torch.zeros_like(values)
    rhs[1:-1] = 6 * (values[2:] - 2 * values[1:-1] + values[:-2])
    second = torch.linalg.solve(system.to(dtype), rhs)
    position = query.to(torch.float64) - 0.5
    segment = position.detach().floor().clamp(0, n - 2).long()
    t = (position - segment).to(dtype)
    y0, y1, m0, m1 = values[segment], values[segment + 1], second[segment], second[segment + 1]
    slope = y1 - y0 - (2 * m0 + m1) / 6
    return y0 + t * (slope + t * (m0 / 2 + t * (m1 - m0) / 6))


def verse(signal: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    """Reshape a pulse designed for a constant gradient to play on a time-varying gradient of the same area.

    Variable-rate selective excitation (Conolly et al., JMR 78:440, 1988): each sample plays where the
    new gradient has covered the same fraction of its area as the constant one at that sample, with the
    amplitude scaled by the gradient, so the small-tip profile stays (and on resonance, the large-tip
    rotation too). The pulse is interpolated with a cubic spline, as ``ss_verse`` of Kerr and Larson's
    spectral-spatial toolbox, but each sample is mapped by its share of the total area.

    Parameters
    ----------
    signal
        Samples of the pulse for a constant gradient, `(n,)`, at least 4; any unit.
    gradient
        The gradient during each sample, `(n,)`, positive; any unit.

    Returns
    -------
        Samples of the pulse for `gradient`, `(n,)`, in the unit of `signal`.
    """
    if signal.shape != gradient.shape or signal.ndim != 1:
        raise ValueError('signal and gradient must be one-dimensional with the same number of samples')
    if bool((gradient <= 0).any()):
        raise ValueError('The gradient must be positive during the pulse')
    gradient = gradient.to(torch.float64)
    n, total = len(gradient), gradient.sum()
    reached = torch.cumsum(gradient, 0) - gradient / 2  # area up to the center of each sample
    return n * gradient / total * _spline(signal, n * reached / total)
