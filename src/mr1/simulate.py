"""Simulate a sequence with MRzero and return the signal as mr2 `KData`."""

from pathlib import Path
from tempfile import TemporaryDirectory

import MRzeroCore as mr0  # noqa: N813
import torch
from mr2.data import KData, KTrajectory, SpatialDimension
from mr2.data.traj_calculators import KTrajectoryIsmrmrd

import mr1.seq as pp


def simulate(seq: pp.Sequence, phantom: mr0.VoxelGridPhantom, accuracy: float = 1e-3) -> KData:
    """Simulate a sequence with the phase distribution graph simulation of MRzero.

    The sequence is written to a temporary .seq file and imported by MRzero. The simulated signal is written
    to an ISMRMRD file with the k-space trajectory and the labels of the sequence and read as `KData`.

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
        The simulated k-space data, with the trajectory in units of the field of view.
    """
    with TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        seq.write(str(tmp / 'sequence.seq'))
        mr0_seq = mr0.Sequence.import_file(str(tmp / 'sequence.seq'))
        # The graph is computed on the CPU, where the imported sequence is; the simulation runs on the GPU if available.
        data = phantom.build().cpu()
        graph = mr0.compute_graph(mr0_seq, data, max_state_count=200, min_state_mag=1e-4)
        if torch.cuda.is_available():
            mr0_seq, data = mr0_seq.cuda(), data.cuda()
        signal = mr0.execute_graph(graph, mr0_seq, data, accuracy, accuracy, print_progress=False).cpu()
        mr0.sig_to_mrd(str(tmp / 'signal.mrd'), signal, seq)
        kdata = KData.from_file(tmp / 'signal.mrd', KTrajectoryIsmrmrd())

    # Pulseq k-space positions are in 1/m, mr2 uses cycles per field of view. Rounding removes the floating point
    # noise of calculate_kspace, so that repeated positions, e.g. the centers of radial spokes, are detected as such.
    fov = kdata.header.encoding_fov
    kz, ky, kx = (
        (k * f).round(decimals=6) for k, f in ((kdata.traj.kz, fov.z), (kdata.traj.ky, fov.y), (kdata.traj.kx, fov.x))
    )
    traj = KTrajectory(kz, ky, kx)
    matrix = SpatialDimension(*(max(1, 2 * int(float(k.abs().max()) + 0.5)) for k in (traj.kz, traj.ky, traj.kx)))
    kdata.header.encoding_matrix = matrix
    kdata.header.recon_matrix = matrix
    return KData(header=kdata.header, data=kdata.data, traj=traj)
