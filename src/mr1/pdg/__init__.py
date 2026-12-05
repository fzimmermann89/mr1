"""The phase distribution graph (PDG) simulation engine.

`build_plan` chooses the states to simulate with a prepass on representative tissues;
`execute` simulates all voxels on that plan, differentiably. `lower` turns a `mr1.seq.Sequence`
into the event sequence the engine simulates. `PDGInspector` reconstructs the magnetization at checkpoints
from the states, for debugging (`mr1.inspection`).
"""

from mr1.pdg.data import Voxels
from mr1.pdg.execute import VoxelMotion, execute
from mr1.pdg.graph import ExecutionPlan, Pruning, Tissue, build_plan
from mr1.pdg.inspection import Pathways, PDGInspector, PDGMagnetization
from mr1.pdg.lowering import EventSequence, PulseShapes, lower
from mr1.pdg.pulses import PulseModel

__all__ = [
    'EventSequence',
    'ExecutionPlan',
    'PDGInspector',
    'PDGMagnetization',
    'Pathways',
    'Pruning',
    'PulseModel',
    'PulseShapes',
    'Tissue',
    'VoxelMotion',
    'Voxels',
    'build_plan',
    'execute',
    'lower',
]
