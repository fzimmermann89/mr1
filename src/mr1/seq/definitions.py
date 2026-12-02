"""The definitions of a Pulseq file: known keys with their types, and free keys."""

from collections.abc import Sequence
from typing import Any

from typing_extensions import TypedDict

Numbers = Sequence[float]
"""Several numbers, written space-separated; a file reads back as a list of floats."""


class Definitions(TypedDict, total=False, extra_items=Any):
    """The ``[DEFINITIONS]`` of a Pulseq file: a dict with typed values for the known keys.

    Any other key is allowed. A number reads back from a file as a float, several numbers as a list of
    floats, anything else as a string. Only the rasters are required in a file; the writer takes them
    from the system limits.
    """

    # reserved by the Pulseq specification (1.4, 1.5)
    GradientRasterTime: float
    """Raster time of gradient shapes [s]; required in a file."""
    RadiofrequencyRasterTime: float
    """Raster time of RF shapes [s]; required in a file."""
    AdcRasterTime: float
    """ADC dwell times are multiples of it [s]; required in a file."""
    BlockDurationRaster: float
    """Block durations are multiples of it [s]; required in a file."""
    Name: str
    """Human-readable name of the sequence; the Siemens interpreter shows 7 characters."""
    FOV: Numbers
    """Field of view in x, y and z [m]."""
    TotalDuration: float
    """Total duration [s]."""
    RequiredExtensions: str
    """Space-separated names of the extensions an interpreter must support; set by the writer."""

    # conventions of the Pulseq demo sequences and the Siemens interpreter (1.5.1)
    TE: float | Numbers
    """Echo time(s) [s]; the Siemens interpreter takes up to 32."""
    TR: float
    """Repetition time [s]."""
    SliceThickness: float
    """Slice thickness [m]; the Siemens interpreter reads `SliceGap` and `SlicePositions` only with it."""
    SliceGap: float
    """Gap between slices [m]."""
    SlicePositions: Numbers
    """Slice positions [m]; on Siemens, switches to 2D multi-slice mode."""
    ReadoutOversamplingFactor: float
    """Readout oversampling of the ADC samples."""
    TargetGriddedSamples: float
    """Ramp sampling: number of readout samples after regridding, with oversampling."""
    TrapezoidGriddingParameters: Numbers
    """Ramp sampling: rise, flat and fall time of the readout, ADC delay and ADC duration [s]."""
    kSpaceCenterSample: float
    """Index of the k-space center sample, from 0; for the scanner reconstruction."""
    kSpaceCenterLine: float
    """Index of the k-space center line, from 0."""
    kSpaceCenterPartition: float
    """Index of the k-space center partition, from 0."""
    PhaseResolution: float
    """Phase resolution relative to the readout resolution."""
    AccelerationFactorPE: float
    """Parallel imaging acceleration along the phase encoding; default: from the reference lines."""
    AccelerationFactor3D: float
    """Parallel imaging acceleration along the partitions."""
    FirstFourierLine: float
    """Parallel imaging: if given, the Siemens interpreter sets the first imaging line to 1, whatever the value."""
    FirstFourier3D: float
    """Parallel imaging: first imaging partition; default: the smallest ``PAR``."""
    FirstRefLine: float
    """Parallel imaging: first reference line."""
    FirstRef3D: float
    """Parallel imaging: first reference partition."""
    OrientationMapping: str
    """Orientation in which the sequence was programmed: ``TRA``, ``COR`` or ``SAG``."""
    Rot_Matrix: Numbers
    """Rotation of the slice, 9 numbers, row by row."""
    ReceiverGainHigh: float
    """1: high receiver gain."""
    MaxAdcSegmentLength: float
    """Largest number of samples of an ADC segment."""
    DominantGradientSwitchingFrequency: float
    """Gradient switching frequency [Hz] for the gradient amplifier load check."""
    Recon_Mode: float
    """Scanner reconstruction; 0: store the data only."""

    # conventions of mrseq
    TI: float | Numbers
    """Inversion time(s) [s]."""
    ReconMatrix: Numbers
    """Reconstructed matrix size in x, y and z."""
