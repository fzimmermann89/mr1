"""Regression against stored signals and gradients.

``data/reference_exact.pt`` holds the inputs (``data/make_inputs.py``) and the unpruned result
(`Pruning.none`), which every exact engine must reproduce.
"""

from pathlib import Path

import pytest
import torch

from mr1.pdg import EventSequence, Pruning, Tissue, Voxels, build_plan, execute
from tests.helper import DEVICES

FIXTURES = ['flash', 'bssfp', 'tse', 'diffusion']
MAX_PRUNED_DISTANCE = 0.05
"""Largest signal difference of the default pruning to the exact result, relative to the largest signal."""
FLOAT32_NOISE = {('bssfp', 'b0'): 3.0}
"""Factor on the absolute tolerance of gradients that float32 cannot resolve better.

The B0 gradient of bSSFP nearly cancels, so rounding of the float32 state values shows as about 1e-4 of
its largest entry: the stored (float32) reference is 1.1e-4 away from the float64 result, which uses 93 %
of the tolerance. In float64 the unchanged tolerance holds.
"""


@pytest.fixture(scope='session')
def reference() -> dict:
    """Signals and gradients without pruning, and their inputs."""
    return torch.load(Path(__file__).parent / 'data' / 'reference_exact.pt')


def run(
    reference: dict, name: str, device: str, pruning: Pruning, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Simulate a reference fixture; return the signal and the gradients of a loss."""

    def cast(value: torch.Tensor) -> torch.Tensor:
        if value.is_complex():
            return value.to(device, dtype.to_complex())
        return value.to(device, dtype) if value.is_floating_point() else value.to(device)

    fixture = reference['fixtures'][name]
    v = {key: cast(value) for key, value in reference['voxels'].items()}
    leaves = {
        'angle': cast(fixture['sequence']['angle']).requires_grad_(),
        'event_time': cast(fixture['sequence']['event_time']).requires_grad_(),
        'gradm': cast(fixture['sequence']['gradm']).requires_grad_(),
        't2': (1 / v['r2']).requires_grad_(),
        't2dash': (1 / v['r2dash']).requires_grad_(),
        'b0': v['b0'].clone().requires_grad_(),
        'd_1e9': (1e9 * v['d']).requires_grad_(),
        'm0': v['m0'].clone().requires_grad_(),
    }
    s = fixture['sequence']
    seq = EventSequence(
        angle=leaves['angle'],
        phase=cast(s['phase']),
        event_time=leaves['event_time'],
        gradm=leaves['gradm'],
        adc=cast(s['adc']),
        adc_phase=cast(s['adc_phase']),
        event_counts=fixture['event_counts'],
    )
    voxels = Voxels(
        m0=leaves['m0'],
        r1=v['r1'],
        r2=1 / leaves['t2'],
        r2dash=1 / leaves['t2dash'],
        d=1e-9 * leaves['d_1e9'],
        b0=leaves['b0'],
        b1=v['b1'],
        pos=v['pos'],
        coil=v['coil'],
        nyquist=v['nyquist'],
    )
    plan = build_plan(seq, [Tissue(*fixture['tissue'])], voxels, pruning)
    signal = execute(plan, seq, voxels, pulses='instantaneous')  # the fixtures have no pulse shapes
    loss = (signal.real + 0.6 * signal.imag).square().sum()
    grads = torch.autograd.grad(loss, list(leaves.values()))
    return signal, dict(zip(leaves, grads, strict=True))


def check(reference: dict, name: str, device: str, dtype: torch.dtype, rtol: float = 2e-4, atol: float = 1e-5) -> None:
    """Compare signal and gradients of a fixture with the reference."""
    fixture = reference['fixtures'][name]
    signal, grads = run(reference, name, device, Pruning.none(), dtype)
    assert signal.dtype == dtype.to_complex()
    scale = fixture['signal'].abs().max()
    torch.testing.assert_close(signal.cpu() / scale, fixture['signal'] / scale, rtol=rtol, atol=atol, check_dtype=False)
    for key, grad in grads.items():
        expected = fixture['grad'][key]
        grad_scale = expected.abs().max().clamp(min=1e-12)
        noise = FLOAT32_NOISE.get((name, key), 1.0) if dtype == torch.float32 else 1.0
        # Relative to the largest entry: near-cancelling gradients (e.g. B0 in balanced sequences) carry float32 noise.
        torch.testing.assert_close(
            grad.cpu() / grad_scale,
            expected / grad_scale,
            rtol=rtol,
            atol=10 * atol * noise,
            check_dtype=False,
            msg=key,
        )


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64], ids=['float32', 'float64'])
@pytest.mark.parametrize('name', FIXTURES)
def test_matches_reference(reference: dict, name: str, dtype: torch.dtype, device: str) -> None:
    check(reference, name, device, dtype)


@pytest.mark.parametrize('name', FIXTURES)
def test_default_pruning_is_close_to_exact(reference: dict, name: str, record_property: pytest.FixtureRequest) -> None:
    expected = reference['fixtures'][name]['signal']
    signal, _ = run(reference, name, 'cpu', Pruning())
    distance = float((signal.detach() - expected).abs().max() / expected.abs().max())
    record_property('distance_to_exact', distance)  # type: ignore[operator]
    print(f'{name}: largest difference of the default pruning to the exact signal {distance:.2e}')  # noqa: T201
    assert distance < MAX_PRUNED_DISTANCE
