"""The order of the readout lines of a sequence: Pulseq labels to mr2 acquisition indices.

`ReadoutLayout` sorts the acquisitions (readout lines) of a sequence by their labels into mr2's
`(other, coils, k2, k1, k0)`, for simulated data and for trajectories alike.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import ismrmrd
import torch
from mr2.data import AcqIdx, AcqInfo, KData, KHeader, KTrajectory, SpatialDimension
from mr2.data.acq_filters import is_image_acquisition
from mr2.data.enums import AcqFlags

from mr1._warn import warn

if TYPE_CHECKING:
    from mr1.seq.sequence import Block, Sequence

ACQ_IDX_FIELDS = {
    'LIN': 'k1',
    'PAR': 'k2',
    'AVG': 'average',
    'SLC': 'slice',
    'ECO': 'contrast',
    'PHS': 'phase',
    'REP': 'repetition',
    'SET': 'set',
    'SEG': 'segment',
}
"""Pulseq counters and the `mr2.data.AcqIdx` fields they become."""

ACQ_FLAGS = {
    'NAV': AcqFlags.ACQ_IS_NAVIGATION_DATA,
    'REV': AcqFlags.ACQ_IS_REVERSE,
    'NOISE': AcqFlags.ACQ_IS_NOISE_MEASUREMENT,
    'REF': AcqFlags.ACQ_IS_PARALLEL_CALIBRATION,
}
"""Pulseq flags and the ISMRMRD acquisition flags they become, as KomaMRI does; ``REF`` with ``IMA`` is
``ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING``. Other labels do not reach the simulation."""

AcquisitionFilter = Callable[[ismrmrd.Acquisition], bool]
"""Decides from its flags and indices whether an acquisition belongs in `KData`, as in `mr2.data.KData.from_file`."""


def label_values(blocks: Sequence | list[Block], acquisitions: list[int]) -> dict[str, torch.Tensor]:
    """Replay the label operations; get the labels at the given blocks.

    Returns the counters of `ACQ_IDX_FIELDS` by AcqIdx name and, if any flag of `ACQ_FLAGS` is used,
    the ISMRMRD acquisition flags as ``'flags'``.
    """
    names = {*ACQ_IDX_FIELDS, *ACQ_FLAGS, 'IMA'}
    used = {label.label for block in blocks for label in block.labels if label.label in names}
    state = dict.fromkeys(used, 0)
    wanted, values = set(acquisitions), {}
    for i, block in enumerate(blocks):
        for label in block.labels:
            if label.label in used:
                state[label.label] = label.value if label.operation == 'SET' else state[label.label] + label.value
        if i in wanted:
            values[i] = dict(state)
    labels = {
        ACQ_IDX_FIELDS[name]: torch.tensor([values[i][name] for i in acquisitions])
        for name in sorted(used & ACQ_IDX_FIELDS.keys())
    }
    if used & ACQ_FLAGS.keys():
        labels['flags'] = torch.tensor([_flags(values[i]) for i in acquisitions])
    return labels


def _flags(state: Mapping[str, int]) -> int:
    """Get the ISMRMRD flags of a label state."""
    flags = AcqFlags.ACQ_NO_FLAG
    for name, flag in ACQ_FLAGS.items():
        if state.get(name):
            flags |= flag
    if state.get('REF') and state.get('IMA'):
        flags ^= AcqFlags.ACQ_IS_PARALLEL_CALIBRATION | AcqFlags.ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING
    return flags.value


def _accepts(criterion: AcquisitionFilter, labels: Mapping[str, torch.Tensor], n: int) -> list[bool]:
    """Apply an mr2 acquisition filter to `n` acquisitions with these labels."""
    fields = {'k1': 'kspace_encode_step_1', 'k2': 'kspace_encode_step_2'}
    accepted = []
    for i in range(n):
        acquisition = ismrmrd.Acquisition()
        for name, value in labels.items():
            if name == 'flags':
                acquisition.flags = int(value[i])
            else:
                setattr(acquisition.idx, fields.get(name, name), int(value[i]))  # ty: ignore[missing-attribute]
        accepted.append(bool(criterion(acquisition)))
    return accepted


GRID_TOLERANCE = 1e-2
"""How far a trajectory sample [encoding grid units] may lie beyond a grid boundary, e.g. on a ramp."""


def encoding_matrix(trajectory: KTrajectory) -> SpatialDimension[int]:
    """Get the matrix a trajectory encodes on its grid: per axis, the smallest grid covering every sample.

    Only k-space coverage counts, so readout oversampling, line counts and readout lengths do not.
    For integer (Cartesian) axes, the size covers ``round(k) + M // 2`` in ``[0, M - 1]`` (even for
    FFT-centered ranges like ``-N//2 .. N//2 - 1``).
    """
    matrix = []
    for k in (trajectory.kz, trajectory.ky, trajectory.kx):
        k = k.detach().double()
        if torch.allclose(k, k.round(), atol=GRID_TOLERANCE):
            lo, hi = round(float(k.min())), round(float(k.max()))
            size = max(1, -2 * lo, 2 * hi + 1)
        else:
            size = max(1, 2 * math.ceil(float(k.abs().max()) - GRID_TOLERANCE))
        matrix.append(size)
    return SpatialDimension(*matrix)


class ReadoutLayout:
    """Sorts the acquisitions (readout lines) that pass a filter by their labels into `(other, coils, k2, k1, k0)`.

    Acquisitions of different lengths cannot be stacked; then all samples form one line.
    """

    def __init__(
        self,
        sizes: tuple[int, ...],
        labels: Mapping[str, torch.Tensor],
        encoding_fov: SpatialDimension[float],
        acquisition_filter_criterion: AcquisitionFilter | None = is_image_acquisition,
        acq_info: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Initialize the layout.

        Parameters
        ----------
        sizes
            Number of samples of each acquisition, in time order.
        labels
            Labels of each acquisition, see `label_values`.
        encoding_fov
            Encoding field of view [m].
        acquisition_filter_criterion
            Which acquisitions to include, as in `mr2.data.KData.from_file`; None for all.
        acq_info
            Further fields of `mr2.data.AcqInfo` of each acquisition, e.g. ``acquisition_time_stamp`` [s].
        """
        if not sizes:
            raise ValueError('The sequence has no ADC samples after its first RF pulse')
        self.sizes, self.labels, self.encoding_fov = sizes, dict(labels), encoding_fov
        self.criterion = acquisition_filter_criterion
        self.selection: torch.Tensor | None = None
        """Indices of the samples of the accepted acquisitions, or None for all."""
        if acquisition_filter_criterion is not None:
            accepted = _accepts(acquisition_filter_criterion, labels, len(sizes))
            if not any(accepted):
                raise ValueError('No acquisition passes acquisition_filter_criterion')
            if not all(accepted):
                starts = [0, *itertools.accumulate(sizes)]
                kept = [i for i, a in enumerate(accepted) if a]
                self.selection = torch.cat([torch.arange(starts[i], starts[i + 1]) for i in kept])
                sizes = tuple(sizes[i] for i in kept)
                labels = {name: value[kept] for name, value in labels.items()}
                acq_info = None if acq_info is None else {name: value[kept] for name, value in acq_info.items()}
        uniform = len(set(sizes)) == 1
        if not uniform:
            warn(
                f'Acquisitions have different lengths {sorted(set(sizes))}; all samples form one line without labels. '
                'Simulate acquisitions of different lengths (e.g. navigators) separately.'
            )
        n_lines, self.samples = (len(sizes), sizes[0]) if uniform else (1, sum(sizes))
        matrix = SpatialDimension(1, n_lines, self.samples)  # placeholder: see `encoding_matrix`
        header = KHeader(recon_matrix=matrix, encoding_matrix=matrix, recon_fov=encoding_fov, encoding_fov=encoding_fov)
        self.order: torch.Tensor | None = None
        self.header = header
        if not uniform:
            return
        idx = {name: value.reshape(-1, 1, 1, 1, 1) for name, value in labels.items() if name != 'flags'}
        idx.setdefault('k1', torch.arange(n_lines).reshape(-1, 1, 1, 1, 1))
        flags = labels.get('flags', torch.zeros(n_lines, dtype=torch.long)).reshape(-1, 1, 1, 1, 1)
        info = {name: value.cpu().reshape(-1, 1, 1, 1, 1) for name, value in (acq_info or {}).items()}
        header.acq_info = AcqInfo(idx=AcqIdx(**idx), flags=flags, **info)  # ty: ignore[invalid-argument-type]
        # Sort line numbers like data to learn the order (1 sample per line suffices).
        line_number = torch.arange(n_lines, dtype=torch.long).reshape(-1, 1, 1, 1, 1)
        zero = torch.zeros(1, 1, 1, 1, 1)
        sorted_lines = KData(header, line_number, KTrajectory(zero, zero, zero)).reshape_by_idx()
        self.order = sorted_lines.data[:, 0, :, :, 0]  # (other, k2, k1)
        self.header = sorted_lines.header

    def reshape(self, values: torch.Tensor) -> torch.Tensor:
        """Reshape values `(adc samples, channels)` of all acquisitions to `(other, channels, k2, k1, k0)`."""
        if self.selection is not None:
            values = values[self.selection.to(values.device)]
        channels = values.shape[1]
        if self.order is None:
            return values.T.reshape(1, channels, 1, 1, -1)
        lines = values.reshape(-1, self.samples, channels)  # (lines, k0, channels)
        return lines[self.order.to(values.device)].permute(0, 4, 1, 2, 3)

    def as_trajectory(self, k: torch.Tensor) -> KTrajectory:
        """Sort k-space positions `(samples, (z, y, x))` [1/m] into a trajectory in units of the encoding grid."""
        k = k * torch.tensor(self.encoding_fov.zyx, dtype=k.dtype, device=k.device)
        kz, ky, kx = self.reshape(k).unbind(1)
        return KTrajectory(kz[:, None], ky[:, None], kx[:, None])
