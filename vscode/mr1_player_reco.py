"""Run the same MR2 functions that Edit in Python copies into the workspace."""

import importlib
import inspect
import math
import os
import runpy
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

import torch
from mr2.data import IData, KData

DIRECT = 'direct_reconstruction'
BUILTINS = Path(__file__).with_name('reconstructions')


def local_modules(root: Path, baseline: set[str]) -> dict[str, str]:
    """Find project imports without touching installed libraries in a local virtualenv."""
    result = {}
    for name in sys.modules.keys() - baseline:
        file = getattr(sys.modules.get(name), '__file__', None)
        if file and Path(file).is_relative_to(root) and 'site-packages' not in Path(file).parts:
            result[name] = file
    return result


@contextmanager
def script_imports(directory: Path) -> Iterator[None]:
    """Use current sibling files, including same-size edits within one second."""
    importlib.invalidate_caches()
    with (
        patch.object(sys, 'path', [str(directory), *sys.path]),
        patch.object(sys, 'dont_write_bytecode', True),
        patch.object(sys, 'pycache_prefix', os.devnull),
    ):
        yield


@cache
def builtin(name: str) -> Callable:
    """Load only bundled solver functions, once per worker."""
    return runpy.run_path(str(BUILTINS / f'{name}.py'))['reconstruct']


@cache
def methods() -> dict:
    """Describe solver parameters directly from the functions copied by Edit in Python."""
    names = {
        DIRECT: 'Direct reconstruction',
        'sense': 'Iterative SENSE',
        'tv': 'TV',
        'tgv': 'TGV',
        'wavelet': 'Wavelet',
        'grappa': 'GRAPPA',
        'low_rank': 'Low rank',
        'snraware': 'SNRAware',
        'quantitative': 'Quantitative mapping',
    }
    enums = {
        'dcf': ['voronoi', 'pipe'],
        'mode': ['global', 'local'],
        'signal_model': ['t2', 't2star', 'inversion', 'saturation', 'molli'],
        'matching': ['magnitude', 'complex'],
    }
    types = {float: 'number', int: 'integer', str: 'string'}
    result = {}
    for key, name in names.items():
        fields = {}
        # Direct uses two independent examples to keep the default script minimal.
        if key == DIRECT:
            fields['dcf'] = {'enum': enums['dcf'], 'default': 'voronoi'}
        fn = builtin('pipe' if key == DIRECT else key)
        for k, param in inspect.signature(fn).parameters.items():
            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                field = {'enum': enums[k]} if k in enums else {'type': types[type(param.default)]}
                fields[k] = {**field, 'default': param.default}
        result[key] = {'name': name, 'fields': fields}
    return result


def labels(options: dict) -> list[str]:
    """Label the three maps returned by the quantitative example."""
    parameter = {'t2': 'T2', 't2star': 'T2*'}.get(options.get('signal_model', 't2'), 'T1')
    return [parameter + ' (ms)', 'Amplitude', 'Relative residual']


def run(kdata: KData, method: str = DIRECT, **options: object) -> IData | torch.Tensor:
    """Resolve only bundled methods. Older saved files can still import run."""
    if method not in (catalog := methods()):
        raise ValueError(f'Unknown reconstruction: {method}')
    fields = catalog[method]['fields']
    for key, value in options.items():
        if key not in fields:
            raise ValueError(f'Unknown setting: {key}')
        field = fields[key]
        if 'enum' in field and value not in field['enum']:
            raise ValueError(f'Choose {key} from {field["enum"]}.')
        if field.get('type') in ('number', 'integer'):
            minimum = 0 if key in ('series_dim', 'stride', 'regularization', 'second_order_ratio') else 1
            if key == 'noise_percent':
                minimum = 0.001
            if not math.isfinite(value) or value < minimum or (field['type'] == 'integer' and type(value) is not int):
                raise ValueError(f'Invalid {key}.')
    if method == DIRECT:
        if options.pop('dcf', 'voronoi') == 'pipe':
            method = 'pipe'
        else:
            options.pop('dcf_iterations', None)
    return builtin(method)(kdata, **options)


def call_script(path: Path, entry: str, argument: object) -> object:
    """Keep local imports scoped to a single execution of an editable file."""
    baseline = set(sys.modules)
    try:
        with script_imports(path.parent), torch.enable_grad():
            function = runpy.run_path(str(path)).get(entry)
            if not callable(function):
                raise ValueError(f'Define {entry} in {path.name}.')
            return function(argument)
    finally:
        for name in local_modules(path.parent, baseline):
            del sys.modules[name]


def custom(path: Path, kdata: KData) -> torch.Tensor:
    """Run a saved reconstruction on a private copy of the input."""
    result = call_script(path, 'reconstruct', kdata)
    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, IData):
        return result.data
    raise TypeError('Return an MR2 IData or a torch.Tensor from reconstruct(kdata).')
