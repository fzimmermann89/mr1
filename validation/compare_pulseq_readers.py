"""Generate a small interchange fixture and compare ADC trajectories.

Run with Python, PyPulseq 1.5 and mr1. Supply an empty output directory.
For an independent comparison in MATLAB or Octave with the Pulseq toolbox
on the path, run the three commands printed at the end in that directory.
"""
# ruff: noqa: T201 (command-line output)

import argparse
from pathlib import Path

import numpy as np
import pypulseq as pp

from mr1.seq import Sequence


def main(directory: Path) -> None:
    """Compare the ADC trajectories before and after the mr1 round trip."""
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError('Choose an empty directory for the comparison files.')
    design = pp.Sequence()
    rf = pp.make_block_pulse(np.pi / 6, duration=0.001, use='excitation')
    gx = pp.make_trapezoid('x', flat_area=32 / 0.24, flat_time=0.0032)
    adc = pp.make_adc(32, duration=0.0032, delay=gx.rise_time)
    for _ in range(4):
        design.add_block(rf)
        design.add_block(gx, adc)
    design.set_definition('FOV', [0.24, 0.24, 0.005])
    design.write(str(directory / 'original.seq'))
    Sequence.read(directory / 'original.seq').write(directory / 'mr1.seq')
    exported = pp.Sequence()
    exported.read(str(directory / 'mr1.seq'))
    valid, issues = exported.check_timing()
    if not valid:
        raise ValueError(issues)
    trajectory = exported.calculate_kspace()[0]
    np.savetxt(directory / 'trajectory.csv', trajectory, delimiter=',', fmt='%.17g')
    print('ADC trajectory shape', trajectory.shape)
    print('Maximum change in cycles/m', np.max(np.abs(trajectory - design.calculate_kspace()[0])))
    print("s = mr.Sequence(); s.read('mr1.seq');")
    print('[ok, issues] = s.checkTiming(); assert(ok); [k, t] = s.calculateKspacePP();')
    print("delta = k - dlmread('trajectory.csv', ','); disp(max(abs(delta(:))));")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
