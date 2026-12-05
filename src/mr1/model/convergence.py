"""Convergence diagnostics: how much the simulated signal changes with the accuracy settings of the model.

The PDG simulation is approximate in its settings: `mr1.pdg.Pruning` drops weak states, and ``slice_samples``
resolves each voxel at a few positions only. `check_convergence` simulates a sequence with a ladder of values for each
setting, from loose to tight, and compares the complex signal of every ADC

- with the tightest setting (self-convergence): what a looser setting costs, and whether the tightest is converged,
  i.e. whether its last step still changes the signal;
- with an independent reference, e.g. another simulator: the error left at the tightest setting is the disagreement
  of the models (discretization, pulse model, conventions), which no setting of the ladders reduces.

Signals are compared per ADC and per component (e.g. metabolite) of the maps. Errors are relative to the strongest
ADC of the reference component, so ADCs without signal (suppressed metabolites, nulled echoes) neither inflate the
error nor hide it, and their phase, which is noise, is not reported.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping
from collections.abc import Sequence as SequenceType
from typing import Any

import torch

from mr1.model.phantom import make_voxels, maps_shape
from mr1.model.signal_model import Maps, PDGSignalModel, tissues_from_voxels
from mr1.pdg.execute import execute
from mr1.pdg.graph import build_plan
from mr1.pdg.lowering import EventSequence, lower
from mr1.seq.sequence import Sequence

TOTAL = 'total'
"""Name of the signal of all components together."""


@dataclasses.dataclass(frozen=True)
class ADCDifference:
    """Difference of a complex signal from a reference, per ADC."""

    error: torch.Tensor
    """`(adcs,)` ‖signal - reference‖ of each ADC, relative to ‖reference‖ of the strongest ADC of the reference."""
    phase: torch.Tensor
    """`(adcs,)` phase of the signal relative to the reference [rad], the angle of their inner product;
    NaN for weak ADCs and where the inner product is zero (no signal, or orthogonal coil signals)."""
    weak: torch.Tensor
    """`(adcs,)` ADCs whose reference is weaker than ``phase_floor`` times the strongest ADC: no phase."""
    relative_error: float
    """‖signal - reference‖ / ‖reference‖ over all ADCs."""
    difference: torch.Tensor
    """`(adcs,)` ‖signal - reference‖ of each ADC, in the units of the signal."""
    weight: torch.Tensor
    """`(adcs,)` ‖reference‖² of each ADC."""

    @property
    def max_error(self) -> float:
        """Largest error of an ADC, relative to the strongest ADC of the reference."""
        return float(self.error.max()) if self.error.numel() else 0.0

    @property
    def max_difference(self) -> float:
        """Largest ‖signal - reference‖ of an ADC, in the units of the signal."""
        return float(self.difference.max()) if self.difference.numel() else 0.0

    @property
    def max_phase(self) -> float:
        """Largest absolute phase difference of the ADCs with a phase [rad]; NaN if none has one."""
        phase = self.phase[~self.phase.isnan()].abs()
        return float(phase.max()) if phase.numel() else math.nan

    @property
    def rms_phase(self) -> float:
        """Root mean square phase difference of the ADCs with a phase, weighted by ‖reference‖² [rad].

        NaN if none has one. Unlike `max_phase`, an ADC barely above the floor counts little.
        """
        valid = ~self.phase.isnan()
        weight = self.weight[valid]
        if not weight.numel():
            return math.nan
        return float((weight * self.phase[valid].square()).sum().div(weight.sum()).sqrt())


def compare_adcs(
    signal: torch.Tensor,
    reference: torch.Tensor,
    acquisitions: SequenceType[int],
    phase_floor: float = 1e-2,
) -> ADCDifference:
    """Compare a complex signal with a reference, ADC by ADC.

    Parameters
    ----------
    signal
        Samples in time order, `(samples, coils)` as returned by `mr1.pdg.execute`, or `(samples,)`.
    reference
        The reference, the same shape; `(samples,)` also for a signal of one coil.
    acquisitions
        Number of samples of each ADC, e.g. `mr1.pdg.EventSequence.acquisitions`.
    phase_floor
        Report no phase for ADCs whose reference is weaker than this fraction of the strongest ADC: their phase
        is that of numerical noise or of a signal that is suppressed on purpose.

    Returns
    -------
        Errors and phase differences of every ADC.
    """
    signal, reference = (x[:, None] if x.ndim == 1 else x for x in (signal, reference))
    if signal.ndim != 2 or signal.shape != reference.shape:
        raise ValueError(
            f'signal {tuple(signal.shape)} and reference {tuple(reference.shape)} need the same shape (samples, coils)'
        )
    if sum(acquisitions) != signal.shape[0]:
        raise ValueError(f'{signal.shape[0]} samples, but the acquisitions add up to {sum(acquisitions)}')
    signal = signal.detach().to(torch.complex128)
    reference = reference.detach().to(device=signal.device, dtype=torch.complex128)
    adc = torch.repeat_interleave(
        torch.arange(len(acquisitions), device=signal.device),
        torch.tensor(acquisitions, device=signal.device, dtype=torch.long),
    )

    def per_adc(values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(acquisitions), dtype=values.dtype, device=values.device).index_add(0, adc, values)

    difference = per_adc((signal - reference).abs().square().sum(-1)).sqrt()
    norm = per_adc(reference.abs().square().sum(-1)).sqrt()
    inner = per_adc((reference.conj() * signal).sum(-1))
    scale = norm.max() if norm.numel() else norm.new_zeros(())
    # Without any reference signal, any difference is infinitely large and no difference is none.
    error = difference / scale if scale > 0 else torch.where(difference > 0, math.inf, 0.0)
    weak = norm <= phase_floor * scale
    phase = torch.where(weak | (inner == 0), math.nan, inner.angle())
    total = float(norm.square().sum().sqrt())
    total_difference = float(difference.square().sum().sqrt())
    relative = total_difference / total if total > 0 else (math.inf if total_difference > 0 else 0.0)
    return ADCDifference(error.cpu(), phase.cpu(), weak.cpu(), relative, difference.cpu(), norm.square().cpu())


def component_maps(maps: Maps, component: int) -> dict[str, torch.Tensor | None]:
    """Keep the magnetization of one component (first tissue dimension, e.g. a metabolite) of the maps.

    ``m0`` and ``initial`` of the other components are zero; their other maps stay. With exchange, the signal of
    a component includes the magnetization it passes to the other pools.
    """
    shape = maps_shape(maps)
    if len(shape) != 4:
        raise ValueError(f'Components need maps (components, z, y, x), got shape {tuple(shape)}')
    if not 0 <= component < shape[0]:
        raise ValueError(f'Component {component} out of range for {shape[0]} components')
    out = dict(maps)
    for name in ('m0', 'initial'):
        value = maps.get(name)
        if value is not None:
            keep = torch.zeros(shape[0], 1, 1, 1, dtype=torch.bool, device=value.device)
            keep[component] = True
            out[name] = torch.where(keep, value.expand(shape), 0)
    return out


@dataclasses.dataclass(frozen=True)
class Simulation:
    """Signals of every component with one set of model options."""

    options: dict[str, Any]
    """Arguments of `mr1.PDGSignalModel`."""
    signals: dict[str, torch.Tensor]
    """Signal `(samples, coils)` in time order, by component."""
    state_count: int
    """States of the plan of all components together."""
    seconds: float
    """Wall time of building the plans and simulating all components."""


def simulate_adcs(
    sequence: Sequence,
    maps: Maps,
    components: Mapping[str, int] | None = None,
    events: EventSequence | None = None,
    **options: Any,
) -> Simulation:
    """Simulate the signal of every ADC sample, of all components together and of each one.

    Parameters
    ----------
    sequence
        The sequence.
    maps
        Parameter maps by name, see `mr1.PDGSignalModel`.
    components
        Names of components (first tissue dimension of the maps) to simulate alone, see `component_maps`.
    events
        The lowered sequence on the device of the maps, if already at hand; it must match ``max_pulse_segment``.
    options
        Further arguments of `mr1.PDGSignalModel`.

    Returns
    -------
        The signals, by component, and `TOTAL` for all of them.
    """
    model = PDGSignalModel(sequence, **options)
    device = maps['m0'].device  # ty: ignore[missing-union-attribute]
    if events is None:
        events = lower(sequence, model.max_pulse_segment).to(device)
    signals = {}
    state_count = 0
    start = time.perf_counter()
    jobs = {TOTAL: dict(maps)} | {name: component_maps(maps, i) for name, i in (components or {}).items()}
    with torch.no_grad():
        for name, job in jobs.items():
            # as PDGSignalModel builds its plan and simulates, without lowering the sequence again
            voxels = make_voxels(job, model.fov, model.csm, model.voxel_shape, model.m0_threshold, model.slice_samples)
            plan = build_plan(events, tissues_from_voxels(voxels), voxels, model.pruning, model.pulses)
            if name == TOTAL:
                state_count = plan.state_count
            signals[name] = execute(plan, events, voxels, pulses=model.pulses)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    return Simulation(options, signals, state_count, time.perf_counter() - start)


@dataclasses.dataclass(frozen=True)
class ConvergenceEntry:
    """One setting and component of a convergence study."""

    ladder: str
    """The setting varied, ``'tight'`` for the tightest setting and ``'loosest'`` for all settings at their first
    value."""
    index: int
    """Position of its value in the ladder; 0 for ``'tight'`` and ``'loosest'``."""
    label: str
    """Its value, for display."""
    component: str
    """The component, or `TOTAL`."""
    to_tight: ADCDifference
    """Difference from the tightest setting."""
    to_reference: ADCDifference | None
    """Difference from the reference, if one is given for the component."""
    state_count: int
    """States of the plan."""
    seconds: float
    """Wall time of the simulation of all components."""


@dataclasses.dataclass(frozen=True)
class ConvergenceReport:
    """Result of `check_convergence`."""

    entries: tuple[ConvergenceEntry, ...]
    """Every setting and component; the tightest setting first."""
    acquisitions: tuple[int, ...]
    """Samples of each ADC."""
    tolerance: float
    """Errors at or below this fraction of the strongest ADC count as converged."""

    def entry(self, ladder: str, index: int = 0, component: str = TOTAL) -> ConvergenceEntry:
        """Get the entry of the value at ``index`` of a ladder (``'tight'`` or ``'loosest'``: 0) and a component."""
        for entry in self.entries:
            if (entry.ladder, entry.index, entry.component) == (ladder, index, component):
                return entry
        raise KeyError((ladder, index, component))

    def reference_error(self, component: str = TOTAL) -> float | None:
        """Error of the tightest setting from the reference: the disagreement no setting of the ladders reduces."""
        difference = self.entry('tight', 0, component).to_reference
        return None if difference is None else difference.max_error

    def last_step(self, ladder: str, component: str = TOTAL) -> float:
        """Error of the value before the tightest of a ladder.

        How far the tightest value may still be from convergence.
        """
        entries = [e for e in self.entries if e.ladder == ladder and e.component == component]
        return entries[-1].to_tight.max_error if entries else 0.0

    def status(self, entry: ConvergenceEntry) -> str:
        """Classify an entry.

        ``'converged'``: its error from the tightest setting is within `tolerance`. ``'closer to reference'``:
        not, and its largest difference from the reference is less than half that of the tightest setting: either the
        reference
        makes the same approximation as this setting (e.g. one point per voxel), or the tightest setting is the
        less accurate one (not converged, or the setting is broken for this sequence).
        ``'within reference error'``: its largest difference from the tightest setting is at most the largest
        difference of the tightest setting from the reference, so a comparison with the reference cannot tell the
        two apart. Differences are compared in the units of the signal, not relative to different references.
        ``'not converged'``: larger than both.
        For the tightest setting: ``'tight'``, or ``'tight, unconverged'`` if a ladder's last step exceeds
        `tolerance`.
        """
        if entry.ladder == 'tight':
            ladders = {e.ladder for e in self.entries if e.ladder not in ('tight', 'loosest')}
            if any(self.last_step(ladder, entry.component) > self.tolerance for ladder in ladders):
                return 'tight, unconverged'
            return 'tight'
        error = entry.to_tight.max_error
        if error <= self.tolerance:
            return 'converged'
        floor = self.entry('tight', 0, entry.component).to_reference
        if floor is None or entry.to_reference is None:
            return 'not converged'
        if entry.to_reference.max_difference < floor.max_difference / 2:
            return 'closer to reference'
        if entry.to_tight.max_difference <= floor.max_difference:
            return 'within reference error'
        return 'not converged'

    def __str__(self) -> str:
        """Get a table of all entries."""
        header = (
            f'{"setting":<44} {"component":<12} {"states":>7} {"time/s":>7} '
            f'{"to tight":>9} {"phase/°":>8} {"to ref":>9} {"phase/°":>8}  status'
        )
        lines = [
            'Errors: worst ADC, relative to the strongest ADC of the component. '
            'Phase: RMS over the ADCs above the floor, weighted by their power.',
            header,
            '-' * len(header),
        ]
        for e in self.entries:
            name = e.label if e.ladder in ('tight', 'loosest') else f'{e.ladder}={e.label}'
            ref = e.to_reference
            ref_text = (
                f'{"-":>9} {"-":>8}' if ref is None else f'{ref.max_error:9.2e} {math.degrees(ref.rms_phase):8.3f}'
            )
            tight_text = (
                f'{"-":>9} {"-":>8}'
                if e.ladder == 'tight'
                else f'{e.to_tight.max_error:9.2e} {math.degrees(e.to_tight.rms_phase):8.3f}'
            )
            lines.append(
                f'{name:<44.44} {e.component:<12} {e.state_count:>7} {e.seconds:>7.2f} {tight_text} {ref_text}  '
                f'{self.status(e)}'
            )
        return '\n'.join(lines)


def label(value: Any) -> str:
    """Get a short label of a setting value; dataclasses (e.g. `mr1.pdg.Pruning`) by their field values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = (getattr(value, f.name) for f in dataclasses.fields(value))
        return f'{type(value).__name__}({",".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in fields)})'
    return repr(value)


def check_convergence(
    sequence: Sequence,
    maps: Maps,
    ladders: Mapping[str, SequenceType[Any]],
    components: Mapping[str, int] | None = None,
    reference: Mapping[str, torch.Tensor] | torch.Tensor | None = None,
    tolerance: float = 1e-3,
    phase_floor: float = 1e-2,
    **options: Any,
) -> ConvergenceReport:
    """Check how the simulated signal converges with the accuracy settings of `mr1.PDGSignalModel`.

    The tightest setting has every ladder at its last value. Each other value of a ladder is simulated with the
    other ladders at their tightest values, and, with several ladders, all ladders at their first value
    (``'loosest'``, e.g. the defaults).

    Parameters
    ----------
    sequence
        The sequence.
    maps
        Parameter maps by name, see `mr1.PDGSignalModel`.
    ladders
        Values of arguments of `mr1.PDGSignalModel` from loose to tight, e.g.
        ``{'pruning': [Pruning(), Pruning(1e-3, 1e-3, 400, 1e-6)], 'slice_samples': [1, 3]}``.
    components
        Components (first tissue dimension of the maps, e.g. metabolites) to also check alone, by name.
        Errors of a component are relative to its own strongest ADC: a weak component is not hidden by a strong
        one, see `component_maps`.
    reference
        Independent reference signal in time order, `(samples,)` or `(samples, coils)`, of all components
        together, or by component name (`TOTAL` for all), e.g. from another simulator.
    tolerance
        Error (relative to the strongest ADC) up to which a setting counts as converged.
    phase_floor
        See `compare_adcs`.
    options
        Further arguments of `mr1.PDGSignalModel`, the same for every setting.

    Returns
    -------
        The report; ``print`` it for a table.
    """
    if not ladders or any(len(values) == 0 for values in ladders.values()):
        raise ValueError('Every ladder needs at least one value')
    if overlap := set(ladders) & set(options):
        raise ValueError(f'{sorted(overlap)} are given as both ladders and options')
    if isinstance(reference, torch.Tensor):
        reference = {TOTAL: reference}
    reference = dict(reference or {})
    if TOTAL in (components or {}):
        raise ValueError(f'{TOTAL!r} names the signal of all components; choose another component name')
    names = [TOTAL, *(components or {})]
    if unknown := set(reference) - set(names):
        raise ValueError(f'References for unknown components {sorted(unknown)}')
    tight = {name: values[-1] for name, values in ladders.items()}
    runs: list[tuple[str, int, str, dict[str, Any]]] = [('tight', 0, 'tight', tight)]
    for name, values in ladders.items():
        runs += [(name, i, label(value), tight | {name: value}) for i, value in enumerate(values[:-1])]
    if len(ladders) > 1 and any(len(values) > 1 for values in ladders.values()):
        runs.append(('loosest', 0, 'loosest', {name: values[0] for name, values in ladders.items()}))

    device = maps['m0'].device  # ty: ignore[missing-union-attribute]
    lowered: dict[float | None, EventSequence] = {}
    tight_simulation: Simulation | None = None
    entries = []
    for ladder, index, value_label, settings in runs:
        segment = (options | settings).get('max_pulse_segment')
        if segment not in lowered:
            lowered[segment] = lower(sequence, segment).to(device)
        simulation = simulate_adcs(sequence, maps, components, lowered[segment], **(options | settings))
        tight_simulation = tight_simulation or simulation
        acquisitions = lowered[segment].acquisitions
        for name in names:
            signal = simulation.signals[name]
            to_tight = compare_adcs(signal, tight_simulation.signals[name], acquisitions, phase_floor)
            to_reference = (
                compare_adcs(signal, reference[name], acquisitions, phase_floor) if name in reference else None
            )
            entries.append(
                ConvergenceEntry(
                    ladder,
                    index,
                    value_label,
                    name,
                    to_tight,
                    to_reference,
                    simulation.state_count,
                    simulation.seconds,
                )
            )
    return ConvergenceReport(tuple(entries), next(iter(lowered.values())).acquisitions, tolerance)
