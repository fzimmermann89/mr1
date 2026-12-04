"""Build every mrseq sequence with pypulseq or with mr1.seq and write it to a .seq file.

Usage: python build_mrseq.py {pypulseq|mr1} OUTDIR [NAME ...]

With ``mr1``, ``import pypulseq`` resolves to ``mr1.seq``; the scripts are not changed.
"""
# ruff: noqa: T201 (command-line output)

import importlib
import inspect
import json
import sys
import time
import traceback
from pathlib import Path

backend, out = sys.argv[1], Path(sys.argv[2])
names = sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)

if backend == 'mr1':
    import mr1.seq

    sys.modules['pypulseq'] = mr1.seq
    for sub in ('rotate', 'opts'):  # mrseq imports two pypulseq submodules
        sys.modules[f'pypulseq.{sub}'] = mr1.seq

import mrseq.sequences  # noqa: E402

SEQUENCES = sorted(p.stem for p in Path(mrseq.sequences.__file__).parent.glob('*.py') if p.stem != '__init__')
results = {}
for name in names or SEQUENCES:
    module = importlib.import_module(f'mrseq.sequences.{name}')
    from mrseq.utils import sys_defaults

    kwargs = {'system': sys_defaults, 'show_plots': False, 'test_report': False}
    parameters = inspect.signature(module.main).parameters
    if 'mrd_header_file' in parameters:
        kwargs['mrd_header_file'] = None
    kwargs = {k: v for k, v in kwargs.items() if k in parameters}
    start = time.perf_counter()
    try:
        seq, *_ = module.main(**kwargs)
        if isinstance(seq, tuple):
            seq = seq[0]
        seq.write(str(out / f'{name}.seq'))
        duration = seq.duration()[0] if backend == 'pypulseq' else seq.duration
        results[name] = {'ok': True, 'duration': float(duration), 'seconds': time.perf_counter() - start}
    except Exception as error:
        results[name] = {'ok': False, 'error': f'{type(error).__name__}: {error}', 'trace': traceback.format_exc()}
    print(name, 'ok' if results[name]['ok'] else results[name]['error'][:200], flush=True)
(out / 'results.json').write_text(json.dumps(results, indent=1))
