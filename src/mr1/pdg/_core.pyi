"""Rust extension of the PDG engine, see ``rust/lib.rs``."""

from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

class GraphArrays(TypedDict):
    """States are numbered layer by layer, inside a layer as ``[Z(0, 0), other Z, measured F, other F]``."""

    layer_sizes: NDArray[np.int64]
    measured_counts: NDArray[np.int64]
    parent: NDArray[np.int64]
    mirrored: NDArray[np.bool_]
    transverse: NDArray[np.bool_]
    emitted: NDArray[np.float64]
    latent: NDArray[np.float64]
    kt: NDArray[np.float64]
    edge_source: NDArray[np.int64]
    edge_target: NDArray[np.int64]
    edge_relation: NDArray[np.int64]

def build_graph(
    angle: NDArray[np.float64],
    phase: NDArray[np.float64],
    b1: list[float],
    event_counts: list[int],
    event_time: NDArray[np.float64],
    gradm: NDArray[np.float64],
    adc: NDArray[np.bool_],
    tissues: NDArray[np.float64],
    min_emitted_signal: float,
    min_latent_signal: float,
    max_state_count: int | None,
    min_state_mag: float,
    nyquist: list[float],
    voxel_shape: Literal['sinc', 'box', 'point'],
    kt_grid: list[float] | None = None,
) -> GraphArrays: ...
