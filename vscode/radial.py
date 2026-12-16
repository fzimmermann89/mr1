"""Play a spoke, then try changing the flip angle."""

from mr1.library.parts.pulses import rf_spoiling_phases
from mr1.library.parts.radial import radial_flash_kernel
from mr1.library.parts.sampling import GOLDEN_ANGLE_HALF_CIRCLE
from mr1.library.parts.system import SYSTEM
from mr1.seq import Sequence, make_label

fov = 0.16
matrix = 64
spokes = 48

kernel = radial_flash_kernel(
    SYSTEM,
    flip_angle=18,
    slice_thickness=0.008,
    fov=fov,
    n_readout=matrix,
    bandwidth_per_pixel=800,
    tr=0.008,
)
phases = rf_spoiling_phases(84)
seq = Sequence(system=SYSTEM)

for i in range(spokes):
    seq += kernel.spoke(
        angle=i * GOLDEN_ANGLE_HALF_CIRCLE,
        phase=next(phases),
        labels=(make_label('LIN', i),),
    )

seq.definitions.update(
    FOV=[fov, fov, 0.008],
    ReconMatrix=(matrix, matrix, 1),
    ReadoutOversamplingFactor=2,
    TE=float(kernel.te),
    TR=float(kernel.tr),
)
