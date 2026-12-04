# Magnetization units, compartment input, and receiver noise

These are three separate choices: what magnetization maps mean, how spins evolve,
and how receiver noise is added. Existing simulations keep their default behavior.
See [the small CPU example](../examples/hyperpolarized_compartment.py).

## Volume integration

`PDGSignalModel(..., magnetization_units='voxel')` is the default: map amplitudes
represent per-cell moments in the existing arbitrary units. Changing the FOV
changes positions, not those moments. `SimPhantom` has the same option.

Use `magnetization_units='density'` for maps expressed as magnetization per m³.
For physical magnetization density in A/m, the integrated moment is A·m².
Alternatively use a declared arbitrary magnetization-density unit per m³. The
clean raw signal approximates

```
s[c,j] = sum_v coil[c,v] * Mxy[v,j] * volume[v] * spatial_phase[v,j]
```

The default volume is `prod(fov.zyx) / prod(map_grid_shape)`, in m³. An optional
positive `voxel_volume` tensor broadcasts to `(z,y,x)` for cell-specific weights.
It changes the integration measure, not the positions or intra-voxel geometry:
this is still a rectangular grid, not a general unstructured mesh. Represent
partial volume through density maps, rather than changing the box dephasing
geometry. Tissue components sum their density contributions within each cell.

Volume enters once, at readout, after map thresholding. Initial magnetization,
thermal recovery, and input are evolved in the same density units. Slice
quadrature samples divide the cell moment equally, and do not create extra
volume. Gradients propagate through both magnetization and explicit volumes.
Default thresholding acts on magnetization amplitudes before volume weighting;
set `m0_threshold=None` when fitting initially zero maps.

Phantom map shapes and returned raw ADC tensors are preserved explicitly:
absolute-tolerance repeat compression must not collapse distinct small SI-valued
volumes or samples. If creating additional mr2 containers downstream, ensure
their repeat-reduction tolerance is appropriate to the chosen units.

At coherent DC, refining the grid over the same uniformly filled object leaves
the signal invariant. Increasing the filled voxel thickness at fixed grid size
increases its moment. Neither statement guarantees an SNR change for a different
sequence: excitation profiles, phase coherence, T1, exchange, RF depletion,
coverage, and coil sensitivity still matter. Uniform volume weighting can be
applied after clean simulation; spatially varying weights belong in the sum.

## Well-mixed compartments

`LongitudinalInput(times, values)` prescribes a piecewise-linear longitudinal
magnetization input `u(t)`. The first dimension of `values` indexes knots; each
knot broadcasts to the existing parameter grid, including its pool dimension.
Times are seconds relative to the **first simulated RF center**, not scanner
sequence start. With pulse splitting this is the first segment center. Initial
magnetization is supplied at that same origin. Leading sequence delays and the
part of the first pulse before that center do not supply input. To model a
preparation/arrival period, evolve its initial state separately or include an
earlier RF event. Endpoint rates are held outside the tabulation; use zero
endpoints for a finite bolus. A single knot defines constant input.

Between RF rotations the longitudinal equation is

```
dM/dt = (K_transfer - diag(outgoing_transfer + washout + R1)) M
        + R1 * M_equilibrium + u(t).
```

As in the existing pool API, `exchange[p,q]` off the diagonal is a positive rate
from q to p. A positive diagonal entry is an additional loss (washout), **not**
the signed diagonal of a generator. Supply physically valid nonnegative rates.
The engine constructs the generator including outgoing transfer automatically.
For no exchange, independent voxels receive input under their own R1.

Input is integrated by augmented matrix exponentials, splitting intervals at
every knot. It is exact for this constant-rate, piecewise-linear model between
RF centers, including zero/singular generators. Thermal recovery is separate.
Input adds only to the zero-order longitudinal state: incoming spins have no
coherent transverse magnetization. Existing transverse states retain their RF
history, T2, diffusion and phase evolution, and undergo the existing slow-exchange
loss convention and washout. Source-only voxels and pools reachable through
exchange are retained even when initially empty.

For finite RF pulses, set `max_pulse_segment` and refine it until the observable
converges. Input, exchange and relaxation evolve between segment-center rotations;
an unsplit pulse does not continuously excite arriving magnetization. The
first-center boundary also moves when segmentation changes; account for this
when comparing prepared initial states. This is a convergent operator-splitting
approximation, not an exact simultaneous affine Bloch solution during a pulse.

For a well-mixed compartment, washout can be `q = flow / compartment_volume`
[1/s], with input density `q * arterial_magnetization_density(t)`. If the arterial
description is concentration, multiply by polarization and the appropriate
conversion to magnetization. Arrival timing and polarization loss upstream must
be represented in that supplied curve. Magnetization is not concentration:
T1 and RF consume polarization, not labeled material. Material mass balance
requires a separate concentration state without T1/RF depletion; do not infer it
from the simulated magnetization. Internal exchange conserves total
longitudinal magnetization only when relaxation and external loss/input are absent.

This implementation has no spatial transport, replacement trajectories,
velocity encoding, transit-time distribution or coherent transverse influx.
Moving voxel positions alone does not provide those boundary/source conditions.

Input values, knot times, rates, map amplitudes and interval durations use tensor
operations with first-order gradients. Event/knot ordering, masking and the graph
are discrete. Keep zero-source voxels with `m0_threshold=None` when fitting input
from zero. The current prepass has no input model, so high-level simulations with
inflow disable signal-based pruning. Use short sequences: state count and matrix
exponential work can grow substantially. Source-free pruning is unchanged.

## Receiver noise and reconstruction

`ReceiverNoise(power_spectral_density, bandwidth)(clean, generator=...)` adds
independent circular complex Gaussian noise **after** deterministic simulation.
Its convention is

```
E[abs(n)**2] = PSD * effective_bandwidth = complex_rms**2
SD(real(n)) = SD(imag(n)) = complex_rms / sqrt(2)
```

PSD is total complex noise power in raw ADC-unit²/Hz, including receiver gain
and digital scaling. Bandwidth is explicitly specified in Hz; it is the integral
of squared filter response normalized to unit passband gain, over both signed
frequencies of complex baseband. An ideal complex Nyquist receiver can use
`bandwidth=1/dwell`. A real receiver's dwell alone does not determine its filter,
effective bandwidth or correlations. This initial model samples independent
noise; effective bandwidth fixes variance but does not implement a filter or its
temporal covariance. Per-channel independent levels can broadcast to the data;
correlated multicoil noise and filtering remain separate future extensions.

Use the same PSD and bandwidth across geometries/RF schedules for the same
receiver calibration. Apply signal gain to the clean signal before adding noise
in the declared ADC units. Avoid peak-relative noise when comparing protocols.
Changing bandwidth by a factor b changes RMS by sqrt(b), under the declared flat
PSD approximation. Changes in coil loading need a new calibration.

No absolute voltage or SNR calibration is implied. Coil sensitivity/gain and
noise-only measurements under matched receiver settings are needed. A header-only
H5 file with zero acquired samples cannot provide this calibration.

mr2's orthonormal Fourier normalization is a separate numerical convention.
For an ideal fully sampled Cartesian grid with N cells, fitting these raw data
using a unitary Fourier operator yields cell moments times sqrt(N), including
coil/gain factors. Divide by sqrt(N) and cell volume once to express a uniform-grid
image as density. Noise must undergo the same reconstruction and rescaling.
Spiral density compensation and iterative or nonlinear reconstruction need their
own noise propagation; do not add another volume or sqrt(N) as a physical gain.
No Fourier operator or reconstruction is changed here.
