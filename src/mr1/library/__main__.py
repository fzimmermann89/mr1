"""Write a sequence of the library to a Pulseq file: ``python -m mr1.library radial_flash [path.seq]``."""

import argparse

import mr1.library

parser = argparse.ArgumentParser(prog='python -m mr1.library', description=__doc__)
parser.add_argument('name', choices=mr1.library.__all__, help='the sequence, with its default parameters')
parser.add_argument('path', nargs='?', help='the file; default: <name>.seq')
args = parser.parse_args()
sequence = getattr(mr1.library, args.name)()
print(sequence, 'timing issues:', sequence.check_timing())
sequence.write(args.path or f'{args.name}.seq')
