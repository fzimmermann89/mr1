"""Simulate a sequence with MRzero and return the signal as mr2 `KData`."""

from pathlib import Path
from tempfile import TemporaryDirectory

import MRzeroCore as mr0  # noqa: N813
import torch
from mr2.data import KData, KTrajectory

from mr1.seq import Sequence
from mr1.seq.layout import encoding_matrix
from mr1.seq.trajectory import readout_layout


def simulate(seq: Sequence, phantom: mr0.VoxelGridPhantom, accuracy: float = 1e-3) -> KData:
    """Simulate a sequence with the phase distribution graph simulation of MRzero.

    The sequence is written to a temporary .seq file and imported by MRzero. The simulated samples are
    sorted into k-space by the labels of the sequence; samples before the first RF pulse are left out.

    Parameters
    ----------
    seq
        The sequence. Its ``FOV`` definition sets the field of view of the k-space data.
    phantom
        The MRzero phantom.
    accuracy
        Minimum emitted and latent signal of the states the simulation keeps.

    Returns
    -------
        The simulated k-space data, with the nominal trajectory in units of the field of view.
    """
    with TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        seq.write(tmp / 'sequence.seq')
        mr0_seq = mr0.Sequence.import_file(str(tmp / 'sequence.seq'))
    # The graph is computed on the CPU, where the imported sequence is; the simulation runs on the GPU if available.
    data = phantom.build().cpu()
    graph = mr0.compute_graph(mr0_seq, data, max_state_count=200, min_state_mag=1e-4)
    if torch.cuda.is_available():
        mr0_seq, data = mr0_seq.cuda(), data.cuda()
    signal = mr0.execute_graph(graph, mr0_seq, data, accuracy, accuracy, print_progress=False).cpu()

    # MRzero leaves out the ADC samples before the first RF pulse.
    first_rf = next((i for i, block in enumerate(seq.blocks) if block.rf is not None), len(seq))
    layout = readout_layout(seq, first_block=first_rf)
    n = sum(layout.sizes)
    if len(signal) < n:
        raise ValueError(f'MRzero returned {len(signal)} samples, but the sequence has {n} after its first RF pulse')
    signal = signal[len(signal) - n :]
    nominal = layout.as_trajectory(seq.calculate_kspace().k_adc.detach()[:, -n:].T.flip(-1))  # (z, y, x)
    # Rounding removes the floating point noise of the k-space calculation, so that repeated positions, e.g. the
    # centers of radial spokes, are detected as such.
    kz, ky, kx = (k.round(decimals=6).to(signal.real.dtype) for k in (nominal.kz, nominal.ky, nominal.kx))
    trajectory = KTrajectory(kz, ky, kx)
    layout.header.encoding_matrix = layout.header.recon_matrix = encoding_matrix(trajectory)
    return KData(layout.header, layout.reshape(signal), trajectory)
