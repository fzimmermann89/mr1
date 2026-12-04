"""Write ``gre_rfshim_matlab.seq`` with MATLAB Pulseq (1.5.1) in Octave, and check mr1's RF_SHIMS against it.

Usage: python tests/data/make_rfshim_matlab.py PULSEQ_MATLAB_DIR OUTDIR [--octave COMMAND]

1. MATLAB Pulseq builds a small version of its demo ``writeGRE_rfShim.m`` (plus shims with other
   magnitudes and a third channel count in a separate file) and writes it; it also writes the shim
   vector of every block as ``getBlock`` returns it.
2. mr1 reads the file: every block must carry the same shim, and the simulation must accept it.
3. mr1 writes the sequence again; MATLAB reads mr1's file and writes the shim vectors it sees,
   which must match mr1's.

OUTDIR/gre_rfshim.seq is the fixture ``tests/data/gre_rfshim_matlab.seq``.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import torch

import mr1
import mr1.seq as ms

BUILD = """
addpath('{matlab}');
sys = mr.opts('MaxGrad', 28, 'GradUnit', 'mT/m', 'MaxSlew', 150, 'SlewUnit', 'T/m/s', ...
    'rfRingdownTime', 20e-6, 'rfDeadTime', 100e-6, 'adcDeadTime', 10e-6);
seq = mr.Sequence(sys);
fov = 224e-3; Nx = 16; Ny = 4; Nrep = 3; thickness = 5e-3; TR = 20e-3; TE = 4.3e-3;
[rf, gz] = mr.makeSincPulse(15*pi/180, 'Duration', 3e-3, 'SliceThickness', thickness, ...
    'apodization', 0.42, 'timeBwProduct', 4, 'system', sys, 'use', 'excitation');
deltak = 1/fov;
gx = mr.makeTrapezoid('x', 'FlatArea', Nx*deltak, 'FlatTime', 3.2e-3, 'system', sys);
adc = mr.makeAdc(Nx, 'Duration', gx.flatTime, 'Delay', gx.riseTime, 'system', sys);
gxPre = mr.makeTrapezoid('x', 'Area', -gx.area/2, 'Duration', 1e-3, 'system', sys);
gzReph = mr.makeTrapezoid('z', 'Area', -gz.area/2, 'Duration', 1e-3, 'system', sys);
phaseAreas = -((0:Ny-1) - Ny/2)*deltak;
delayTE = ceil((TE - mr.calcDuration(gxPre) - gz.fallTime - gz.flatTime/2 - mr.calcDuration(gx)/2) ...
    /seq.gradRasterTime)*seq.gradRasterTime;
delayTR = ceil((TR - mr.calcDuration(gz) - mr.calcDuration(gxPre) - mr.calcDuration(gx) - delayTE) ...
    /seq.gradRasterTime)*seq.gradRasterTime;
for r = 1:Nrep
    for i = 1:Ny
        if r == 1
            seq.addBlock(rf, gz);
        elseif r == 2
            seq.addBlock(rf, gz, mr.makeRfShim([1, exp(1i*2*pi/Nrep*(r-1))]));
        else
            seq.addBlock(rf, gz, mr.makeRfShim([0.7, 0.25*exp(-2.5i)]));
        end
        gyPre = mr.makeTrapezoid('y', 'Area', phaseAreas(i), 'Duration', mr.calcDuration(gxPre), 'system', sys);
        seq.addBlock(gxPre, gyPre, gzReph);
        seq.addBlock(delayTE);
        seq.addBlock(gx, adc);
        seq.addBlock(delayTR);
    end
end
seq.setDefinition('FOV', [fov fov thickness]);
seq.setDefinition('Name', 'gre_rfshim');
seq.write('{out}/gre_rfshim.seq');
seq2 = mr.Sequence(sys);
seq2.addBlock(rf, gz, mr.makeRfShim([1, 1i, -1, 0.5]));
seq2.addBlock(rf, gz, mr.makeRfShim([2, 1, 0]));
seq2.write('{out}/channels.seq');
"""

DUMP = """
addpath('{matlab}');
seq = mr.Sequence();
seq.read('{file}');
fid = fopen('{out}', 'w');
for n = 1:length(seq.blockEvents)
    b = seq.getBlock(n);
    fprintf(fid, '%d', n);
    if isfield(b, 'rfShim') && ~isempty(b.rfShim)
        fprintf(fid, ' %.17g %.17g', [real(b.rfShim.shimVector(:)), imag(b.rfShim.shimVector(:))].');
    end
    fprintf(fid, '\\n');
end
fclose(fid);
"""


def octave(command: str, script: str) -> None:
    with tempfile.NamedTemporaryFile('w', suffix='.m', delete=False) as f:
        f.write(script)
    try:
        result = subprocess.run([command, '--no-gui', '-q', f.name], capture_output=True, text=True, check=False)
    finally:
        Path(f.name).unlink()
    if result.returncode or 'error' in result.stderr.lower():
        raise RuntimeError(f'Octave failed:\n{result.stdout}\n{result.stderr}')
    if 'warning' in (result.stdout + result.stderr).lower():
        print(result.stdout, result.stderr)


def matlab_shims(command: str, matlab: Path, path: Path) -> list[torch.Tensor | None]:
    dump = path.with_suffix('.shims.txt')
    octave(command, DUMP.format(matlab=matlab, file=path, out=dump))
    shims: list[torch.Tensor | None] = []
    for line in dump.read_text().splitlines():
        values = [float(v) for v in line.split()[1:]]
        shims.append(torch.tensor(values, dtype=torch.float64).view(-1, 2).contiguous() if values else None)
    return [None if s is None else torch.view_as_complex(s) for s in shims]


def compare(name: str, ours: ms.Sequence, theirs: list[torch.Tensor | None], tolerance: float) -> None:
    assert len(ours) == len(theirs), f'{name}: {len(ours)} blocks, MATLAB {len(theirs)}'
    worst = 0.0
    for block, shim in zip(ours, theirs, strict=True):
        assert (block.rf_shim is None) == (shim is None), f'{name}: the shims are in different blocks'
        if shim is not None:
            assert block.rf_shim is not None
            worst = max(worst, float((block.rf_shim.weights - shim).abs().max()))
    shimmed = sum(s is not None for s in theirs)
    assert worst <= tolerance, f'{name}: shims differ by {worst}'
    print(f'{name}: {len(theirs)} blocks, {shimmed} shimmed, largest difference {worst:.2e}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('matlab', type=Path, help='the matlab directory of MATLAB Pulseq')
    parser.add_argument('out', type=Path)
    parser.add_argument('--octave', default='octave-cli')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out, matlab = args.out.resolve(), args.matlab.resolve()
    octave(args.octave, BUILD.format(matlab=matlab, out=out))

    for name in ('gre_rfshim', 'channels'):
        written = out / f'{name}.seq'
        # MATLAB writes %g: 6 significant digits.
        seq = ms.Sequence.read(written)
        compare(f'mr1 reads MATLAB {name}', seq, matlab_shims(args.octave, matlab, written), 1e-5)
        ours = out / f'{name}_mr1.seq'
        seq.write(ours)
        compare(f'MATLAB reads mr1 {name}', seq, matlab_shims(args.octave, matlab, ours), 1e-8)
        assert ms.Sequence.read(ours).blocks[0].rf_shim is not None or name == 'gre_rfshim'

    seq = ms.Sequence.read(out / 'gre_rfshim.seq')
    m0 = torch.zeros(1, 16, 16)
    m0[:, 4:12, 4:12] = 1
    channels = torch.stack([torch.ones(1, 16, 16), torch.exp(1j * torch.linspace(0, 3, 16)).expand(1, 16, 16)])
    (data,) = mr1.PDGSignalModel(seq, transmit=channels)(m0, torch.tensor(1.0), torch.tensor(0.1))
    energy = [round(float(d.abs().square().sum()), 2) for d in data.reshape(3, -1)]  # 4 lines per repetition
    print(f'signal energy per repetition (no shim, [1, e^(2πi/3)], [0.7, 0.25 e^(-2.5i)]): {energy}')


if __name__ == '__main__':
    main()
