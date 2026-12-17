"""Reconstruct in-memory MR1 acquisitions, optionally using MRui's image algorithms."""

import math
import runpy
from functools import cache
from pathlib import Path
from typing import Any

import torch
from mr2.data import IData, KData

DIRECT = 'direct_reconstruction'


@cache
def registry() -> tuple[dict, str]:
    """Keep the basic player working without MRui or its web dependencies."""
    try:
        from mrui.algorithms import ALGORITHMS
    except ImportError as error:
        return {}, f'Install MRui in the selected Python environment for more methods ({error}).'
    return {item.id: item for item in ALGORITHMS}, ''


@cache
def methods() -> dict:
    """Expose algorithm-specific fields. The simulation already provides trajectory and coil data."""
    algorithms, _ = registry()
    if not algorithms:
        weights = {
            'dcf': {'title': 'Density compensation', 'enum': ['voronoi', 'pipe'], 'default': 'voronoi'},
            'dcf_iterations': {'title': 'Pipe–Menon iterations', 'type': 'integer', 'minimum': 1, 'default': 10},
        }
        return {
            DIRECT: {'name': 'Direct reconstruction', 'fields': weights},
            'sense': {
                'name': 'Iterative SENSE',
                'fields': {
                    **weights,
                    'iterations': {'title': 'Iterations', 'type': 'integer', 'minimum': 1, 'default': 10},
                    'regularization': {'title': 'Regularization (λ)', 'type': 'number', 'minimum': 0, 'default': 0.01},
                },
            },
        }
    from mrui.reconstruction.base import AlgorithmParamsBase

    common = AlgorithmParamsBase.model_fields
    result = {}
    for key, algorithm in algorithms.items():
        fields = algorithm.params_model.model_json_schema()['properties']
        if key == 'quantitative':
            from mrui.algorithms.signals import SIGNAL_MODELS

            models = {model().model: model.label for model in SIGNAL_MODELS}
            fields['signal_model'] = {'title': 'Signal model', 'enum': list(models), 'labels': models, 'default': 't2'}
            fields['reconstruction']['labels'] = {k: a.name for k, a in algorithms.items()}
        result[key] = {
            'name': algorithm.name,
            'description': algorithm.description,
            'fields': {k: v for k, v in fields.items() if k not in common and k != 'algorithm'},
        }
    return result


def parameters(method: str, options: dict) -> Any:
    """Translate compact signal choices to MRui's default fitting grids."""
    algorithms, _ = registry()
    if method == 'quantitative':
        options = dict(options)
        if isinstance(model := options.get('signal_model', 't2'), str):
            options['signal_model'] = {'model': model}
    return algorithms[method].params_model(csm_algorithm='none', **options)


def run(kdata: KData, method: str = DIRECT, **options: object) -> IData:
    """Run a built-in solver. Saved player scripts can wrap it or use MR2 directly."""
    from mr2.data import DcfData, KTrajectory

    algorithms, _ = registry()
    if method not in methods():
        raise ValueError(f'Unknown reconstruction: {method}. Check the selected environment.')
    unknown = options.keys() - methods()[method]['fields'].keys()
    if unknown:
        raise ValueError(f'Unknown settings for {method}: {sorted(unknown)}')
    if options.get('dcf', 'voronoi') not in ('voronoi', 'pipe'):
        raise ValueError('Choose voronoi or pipe.')
    if method == 'grappa' and not torch.allclose(
        kdata.traj.as_tensor(), kdata.traj.as_tensor().round(), atol=1e-4, rtol=0
    ):
        raise ValueError('GRAPPA needs Cartesian sampling with central calibration lines.')
    if method in ('low_rank', 'quantitative') and kdata.data.shape[:-4].numel() < 2:
        raise ValueError('This method requires at least two frames, echoes or contrasts.')
    grid = kdata.traj
    # Round drift at repeated spoke centers before computing Voronoi cells.
    if options.get('dcf', 'voronoi') == 'voronoi' and (
        'dcf' in methods()[method]['fields'] or method == 'quantitative'
    ):
        grid = KTrajectory.from_tensor(kdata.traj.as_tensor().round(decimals=6))
        if algorithms:
            kdata = KData(kdata.header, kdata.data, grid)
    if algorithms:
        solver = algorithms[method]
        params = parameters(method, options)
        return solver.run(kdata, params)

    from mr2.algorithms.reconstruction import DirectReconstruction, RegularizedIterativeSENSEReconstruction

    for key in ('iterations', 'dcf_iterations'):
        value = options.get(key, 10)
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer.')
    weight = options.get('regularization', 0.01)
    if not isinstance(weight, (float, int)) or not math.isfinite(weight) or weight < 0:
        raise ValueError('Regularization must be finite and nonnegative.')
    if options.get('dcf', 'voronoi') == 'pipe':
        dcf = DcfData.from_traj_pipe(kdata.traj, kdata.header.encoding_matrix, options.get('dcf_iterations', 10))
    else:
        dcf = DcfData.from_traj_voronoi(grid)
    if method == DIRECT:
        solver = DirectReconstruction(kdata, csm=None, dcf=dcf)
    else:
        solver = RegularizedIterativeSENSEReconstruction(
            kdata,
            csm=None,
            dcf=dcf,
            n_iterations=options.get('iterations', 10),
            regularization_weight=kdata.data.real.new_tensor(weight),
        )
    return solver.to(kdata.data.device)(kdata)


def custom(path: Path, kdata: KData) -> torch.Tensor:
    """Reload the saved file on every run. Do not execute user code during discovery."""
    function = runpy.run_path(str(path)).get('reconstruct')
    if not callable(function):
        raise ValueError(f'Define reconstruct(kdata) in {path.name}.')
    result = function(kdata)
    if isinstance(result, torch.Tensor):
        return result

    if isinstance(result, IData):
        return result.data
    raise TypeError('Return an MR2 IData or a torch.Tensor from reconstruct(kdata).')
