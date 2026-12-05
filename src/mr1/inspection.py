"""Opt-in inspection of the magnetization at named checkpoints, for debugging.

A simulation only returns the signal. An inspector also returns the magnetization ``Mx``, ``My`` and ``Mz``
of selected voxels at `Checkpoint` s of the sequence: before and after a pulse, at an ADC sample, or at a
time after a pulse center, e.g. the echo. The result, `Magnetization`, does not depend on how a backend
simulates: the PDG engine reconstructs it from its states (`mr1.pdg.PDGInspector`, which also returns the
states), a direct Bloch simulation of isochromats would read it off. `Inspector` is the interface for both.

Inspection runs a separate simulation of the selected voxels: it does not change the cost or the result of
the ordinary simulation.

Conventions: times are seconds after the center of the first pulse (where the simulation starts), pulses and
ADC samples are counted from zero in time order, as in `mr1.pdg.EventSequence`. The magnetization is in the
sense of the sequence (Pulseq, raw scanner data): spins precess as ``exp(+2πi (f t + k·r))``, and a 90° pulse
of phase 0 turns ``Mz = 1`` into ``My = 1``. The simulation itself runs in the mirror image (see
`mr1.pdg.lowering`): ``Mx + i My`` is the conjugate of the engine's transverse magnetization, and the transmit
field of `mr1.pdg.Voxels` is already in the engine's sense.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import torch

if TYPE_CHECKING:
    from mr1.pdg.data import Voxels

CheckpointKind = Literal['before_pulse', 'after_pulse', 'sample', 'time']
"""Where a `Checkpoint` lies, see its constructors."""


@dataclass(frozen=True)
class Checkpoint:
    """A named point of a sequence at which to inspect the magnetization.

    Create checkpoints with `before`, `after`, `sample` and `at`.
    """

    name: str
    """Name of the checkpoint, to find it in the result."""
    kind: CheckpointKind
    """Where the checkpoint lies."""
    index: int
    """The pulse (``'before_pulse'``, ``'after_pulse'``, ``'time'``) or the ADC sample (``'sample'``)."""
    delay: float = 0.0
    """For ``'time'``: time after the center of the pulse [s]."""

    @classmethod
    def before(cls, pulse: int, name: str | None = None) -> Checkpoint:
        """At the start of the RF shape of ``pulse``: the magnetization the pulse acts on."""
        return cls(f'before pulse {pulse}' if name is None else name, 'before_pulse', pulse)

    @classmethod
    def after(cls, pulse: int, name: str | None = None) -> Checkpoint:
        """At the end of the RF shape of ``pulse``: the magnetization the pulse leaves.

        For a slice-selective pulse this is before the rephasing gradient: the transverse magnetization
        still varies across the slice.
        """
        return cls(f'after pulse {pulse}' if name is None else name, 'after_pulse', pulse)

    @classmethod
    def sample(cls, sample: int, name: str | None = None) -> Checkpoint:
        """At ADC sample ``sample``, counted over the whole sequence in time order (the rows of the signal)."""
        return cls(f'sample {sample}' if name is None else name, 'sample', sample)

    @classmethod
    def at(cls, pulse: int, delay: float, name: str | None = None) -> Checkpoint:
        """At ``delay`` [s] after the center of ``pulse``, e.g. the echo time after the excitation.

        The time must not fall within an RF shape: use `before` and `after` there.
        """
        return cls(f'{delay:g} s after pulse {pulse}' if name is None else name, 'time', pulse, delay)


@dataclass(frozen=True, eq=False)
class Magnetization:
    """The magnetization of selected voxels at checkpoints, relative to the unit ``m0`` of each voxel.

    Without an initial magnetization, ``Mz = 1`` at equilibrium. ``Mx + i My`` is in the sense of the
    sequence, see the module documentation: the signal of a voxel at ADC sample ``i`` is
    ``coil · m0 · conj(mxy) · exp(i adc_phase)`` of the engine, summed over the voxels.
    """

    checkpoints: tuple[Checkpoint, ...]
    """The checkpoints."""
    time: torch.Tensor
    """Time of every checkpoint after the center of the first pulse [s], float64 `(checkpoints,)`."""
    voxel: torch.Tensor
    """Index of every selected voxel in the voxels of the simulation, `(voxels,)`."""
    mxy: torch.Tensor
    """Transverse magnetization ``Mx + i My``, complex `(checkpoints, voxels)`."""
    mz: torch.Tensor
    """Longitudinal magnetization, real `(checkpoints, voxels)`."""

    @property
    def mx(self) -> torch.Tensor:
        """``Mx``, `(checkpoints, voxels)`."""
        return self.mxy.real

    @property
    def my(self) -> torch.Tensor:
        """``My``, `(checkpoints, voxels)`."""
        return self.mxy.imag

    @property
    def vector(self) -> torch.Tensor:
        """``(Mx, My, Mz)``, `(checkpoints, voxels, 3)`."""
        return torch.stack((self.mx, self.my, self.mz), dim=-1)

    def index(self, name: str) -> int:
        """Get the row of the checkpoint ``name``."""
        for i, checkpoint in enumerate(self.checkpoints):
            if checkpoint.name == name:
                return i
        raise KeyError(f'No checkpoint {name!r}')

    def __getitem__(self, name: str) -> torch.Tensor:
        """Get ``(Mx, My, Mz)`` of the selected voxels at the checkpoint ``name``, `(voxels, 3)`."""
        return self.vector[self.index(name)]


class Inspector(Protocol):
    """A simulation backend that inspects the magnetization of a fixed sequence.

    The backend owns the sequence and its settings; a call selects the voxels and the checkpoints. A direct
    Bloch simulation implements it by recording its isochromats at the checkpoint times; the PDG engine by
    reconstructing the magnetization from its states (`mr1.pdg.PDGInspector`).
    """

    def __call__(
        self, voxels: Voxels, checkpoints: Sequence[Checkpoint], voxel: torch.Tensor | None = None
    ) -> Magnetization:
        """Get the magnetization of the voxels ``voxels[voxel]`` (default: all) at the checkpoints.

        With pools (``voxels.exchange``), the backend simulates all pools of the selected spatial voxels and
        returns those selected.
        """
        ...


def nearest_voxels(voxels: Voxels, positions: torch.Tensor) -> torch.Tensor:
    """Select voxels by position: for every pool or tissue component the voxel nearest to each position.

    Parameters
    ----------
    voxels
        The voxels.
    positions
        Positions [m] (z, y, x), `(positions, 3)`.

    Returns
    -------
        Indices into the voxels, `(components, positions)`: one row per pool (``voxels.exchange``) or tissue
        component (``voxels.component``), one row without either. Check ``voxels.pos[index]`` if a component
        may lack voxels near a position.
    """
    positions = positions.to(voxels.pos)
    if voxels.exchange is not None:
        component = torch.arange(voxels.exchange.shape[0], device=voxels.device).repeat_interleave(
            voxels.exchange.shape[2]
        )
    elif voxels.component is not None:
        component = voxels.component
    else:
        component = torch.zeros(len(voxels), dtype=torch.long, device=voxels.device)
    distance = torch.cdist(positions, voxels.pos.detach())  # (positions, voxels)
    rows = []
    for c in torch.unique(component).tolist():
        rows.append(torch.where(component == c, distance, torch.inf).argmin(1))
    return torch.stack(rows)
