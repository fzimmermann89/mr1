"""Write the inputs of the regression fixtures to ``inputs.pt``.

``reference_exact.pt`` holds these inputs together with the unpruned signals and gradients
(`mr1.pdg.Pruning.none`) that `tests/test_reference.py` compares with.
"""

import math
from dataclasses import replace
from pathlib import Path

import torch
from mr2.data import SpatialDimension

from mr1 import SimPhantom
from mr1.model import tissues_from_maps
from mr1.pdg import EventSequence, Tissue, lower
from tests.sequences import bssfp, flash, tse


def phantom(n: int = 16) -> SimPhantom:
    generator = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
    r2 = yy**2 + xx**2
    smooth = lambda scale: 1 + scale * torch.rand(1, n, n, generator=generator)
    return SimPhantom(
        m0=(r2 < 0.8).float()[None] * smooth(0.5),
        t1=0.8 * smooth(1.0),
        t2=0.06 * smooth(1.0),
        t2dash=0.03 * smooth(1.0),
        adc=1e-9 * smooth(2.0),
        b0=10 * (xx + 0.3 * yy)[None],
        relative_b1=(0.9 + 0.2 * yy)[None],
        fov=SpatialDimension(0.005, 0.2, 0.2),
    )


def diffusion(n: int = 16, fov: float = 0.2) -> EventSequence:
    """Spin echo train with strong crushers, so that diffusion matters."""
    seq = lower(tse(n, fov))
    gradm = seq.gradm.clone()
    gradm[:, 0] *= 10
    return replace(seq, gradm=gradm, event_time=seq.event_time * 2)


def main() -> None:
    ph = phantom()
    coil = torch.stack((torch.ones(1, 16, 16), torch.linspace(0.5, 1.5, 16).expand(1, 16, 16) * 1j))
    voxels = ph.voxels(coil)
    fixtures = {}
    cases = {
        'flash': lower(flash(16)),
        'bssfp': lower(bssfp(16)),
        'tse': lower(tse(16)),
        'diffusion': diffusion(),
    }
    for name, seq in cases.items():
        tissue: Tissue = tissues_from_maps(ph.maps())[0]
        fixtures[name] = {
            'sequence': {f: getattr(seq, f) for f in ('angle', 'phase', 'event_time', 'gradm', 'adc', 'adc_phase')},
            'event_counts': seq.event_counts,
            'tissue': (tissue.t1, tissue.t2, tissue.t2dash, tissue.adc),
        }
    voxel_fields = ('m0', 'r1', 'r2', 'r2dash', 'd', 'b0', 'b1', 'pos', 'coil', 'nyquist')
    out = {'voxels': {f: getattr(voxels, f) for f in voxel_fields}, 'fixtures': fixtures}
    assert math.isfinite(out['fixtures']['flash']['tissue'][2])
    torch.save(out, Path(__file__).parent / 'inputs.pt')


if __name__ == '__main__':
    main()
