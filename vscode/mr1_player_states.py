"""One-voxel PDG inspection. Only the requested RF layer crosses the webview boundary."""

from dataclasses import asdict, replace

import torch

from mr1 import SimPhantom, pdg
from mr1.seq import Sequence


class StateProbe:
    """Trace a reference voxel with the selected spin's tissue, position and offset."""

    def __init__(self, seq: Sequence, xyz: list[float], offset: float, t1: float, t2: float):
        if seq.fov is None:
            raise ValueError('Set the sequence FOV to inspect states.')
        events = pdg.lower(seq)
        tissue = pdg.Tissue(t1 / 1000, t2 / 1000)
        # Match the default phantom's voxel size, without simulating the entire grid.
        phantom = SimPhantom(
            torch.ones(1),
            torch.tensor(tissue.t1),
            torch.tensor(tissue.t2),
            replace(seq.fov, x=seq.fov.x / 64, y=seq.fov.y / 64),
            b0=torch.tensor(float(offset)),
        )
        voxels = replace(phantom.voxels(), pos=torch.tensor([xyz[::-1]], dtype=torch.float32) / 1000)
        self.pruning = pdg.Pruning()
        self.plan = pdg.build_plan(events, [tissue], voxels, self.pruning)
        traces: list[pdg.StateTrace] = []
        pdg.execute(self.plan, events, voxels, observe=traces.append)
        self.trace = traces[0]

    def layer(self, layer: int) -> dict:
        """Return coefficients in the PDG convention and all incoming RF edges."""
        plan = self.plan
        if not 0 <= layer <= len(plan.event_counts):
            raise ValueError('Invalid RF layer.')
        start, end = plan.layer_starts[layer : layer + 2]
        measured = start + plan.longitudinal_counts[layer]
        rows = []
        for i in range(start, end):
            kz, ky, kx, tau = self.trace.kt[i].tolist()
            transverse = bool(plan.transverse[i])
            value = self.trace.values[i, 0] * (1 if transverse else 2)
            rows.append(
                {
                    'id': i,
                    'kind': 'F' if transverse else 'Z',
                    'magnitude': float(value.abs()),
                    'phase_deg': float(value.angle().rad2deg()),
                    'k_xyz_per_m': [kx, ky, kz],
                    'tau_ms': tau * 1000,
                    'measured': measured <= i < measured + plan.measured_counts[layer],
                    'parents': [],
                }
            )
        for edge in range(plan.edge_starts[layer], plan.edge_starts[layer + 1]):
            source = plan.layer_starts[layer - 1] + int(plan.edge_source[edge])
            relation = ('++', '+z', 'z+', 'zz', '-+', '-z')[int(plan.edge_relation[edge])]
            rows[int(plan.edge_target[edge])]['parents'].append({'id': source, 'relation': relation})
        return {'layer': layer, 'states': rows, 'pruning': asdict(self.pruning)}
