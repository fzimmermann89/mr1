"""Integration tests for the disposable Python worker."""

import base64
import io
import unittest

from catalog import examples
from PIL import Image
from server import run


class WorkbenchTest(unittest.TestCase):
    """Exercise the same file and process boundary as the browser."""

    @classmethod
    def setUpClass(cls) -> None:
        """Compile the radial FLASH library example once."""
        files = {'radial_flash.py': examples()['radial_flash']['code']}
        cls.scan = run({'files': files, 'entry': 'radial_flash.py'})

    def test_round_trip(self) -> None:
        """Export and reimport the radial scan, preserving timing and ADC locations."""
        scan = self.scan
        self.assertFalse(scan['issues'])
        self.assertEqual(len(scan['blocks']), 260)
        self.assertEqual(scan['blocks'][6]['samples'], 128)
        self.assertEqual(len(scan['trajectory']), 8320)
        self.assertAlmostEqual(scan['trajectory'][128][0], -32 / 0.128, places=4)
        loaded = run({'files': {'scan.seq': scan['source']}, 'entry': 'scan.seq'})
        self.assertEqual(loaded['adc'], scan['adc'])
        self.assertAlmostEqual(loaded['duration'], scan['duration'])
        self.assertFalse(loaded['issues'])

    def test_simulation(self) -> None:
        """Verify MR1 to MR2 reconstruction produces a nonconstant slice."""
        result = run({'files': {'scan.seq': self.scan['source']}, 'entry': 'scan.seq', 'size': 64})
        self.assertEqual(result['shape'], [64, 64])
        self.assertTrue(result['device'])
        self.assertNotIn('ADC block(s) at or before', result['log'])
        image = Image.open(io.BytesIO(base64.b64decode(result['image'])))
        self.assertEqual(image.size, (64, 64))
        self.assertLess(image.getpixel((0, 0)), image.getpixel((40, 26)))

    def test_timing(self) -> None:
        """Retain an invalid block for inspection and prevent export."""
        code = 'import mr1.seq as mr\nsequence = mr.Sequence()\nsequence.add_block(mr.make_delay(0.001003))'
        data = run({'files': {'bad.py': code}, 'entry': 'bad.py'})
        self.assertEqual(data['issues'][0]['block'], 0)
        self.assertIn('raster', data['issues'][0]['message'])
        self.assertIsNone(data['source'])

    def test_path(self) -> None:
        """Workspace files cannot use absolute or parent paths."""
        for name in ('../bad.py', '/tmp/bad.seq', 'dir/test.py'):
            with self.assertRaisesRegex(ValueError, 'flat'):
                run({'files': {name: ''}, 'entry': name})

    def test_written_output(self) -> None:
        """Only files produced by the script are candidates for the fallback."""
        files = {'old.seq': self.scan['source'], 'make.py': 'pass'}
        with self.assertRaisesRegex(ValueError, 'Define an mr1'):
            run({'files': files, 'entry': 'make.py'})
        files['make.py'] = (
            'import mr1.seq as mr\ns = mr.Sequence()\ns.add_block(mr.make_delay(.002))\ns.write("new.seq")'
        )
        data = run({'files': files, 'entry': 'make.py'})
        self.assertAlmostEqual(data['duration'], 2)

    def test_traceback(self) -> None:
        """Return the failing file and line to the console."""
        with self.assertRaisesRegex(ValueError, 'bad.py", line 2'):
            run({'files': {'bad.py': '# test\nraise RuntimeError("failed")'}, 'entry': 'bad.py'})

    def test_native_rotation(self) -> None:
        """A block rotation must change the displayed physical gradient axis."""
        code = """
import math
import mr1.seq as mr

seq = mr.Sequence()
seq.add_block(
    mr.make_trapezoid('x', flat_area=10, flat_time=1e-3),
    mr.make_rotation(phi=math.pi/2),
)
"""
        scan = run({'files': {'rotate.py': code}, 'entry': 'rotate.py'})
        self.assertFalse(scan['issues'])
        self.assertGreater(scan['blocks'][0]['stats']['gy'][0], 0.1)
        self.assertLess(max((abs(v) for _, v in scan['waves'][1]), default=0), 1e-5)
        self.assertTrue(scan['source'])

    def test_rotated_step(self) -> None:
        """A zero-duration ramp has two corners and unbounded slew after rotation."""
        from pathlib import Path

        from worker import inspect_sequence

        import mr1.seq as mr

        seq = mr.Sequence()
        grad = mr.make_trapezoid('x', flat_area=10, flat_time=1e-3)
        grad.rise_time.zero_()
        grad.fall_time.zero_()
        seq.add_block(grad, mr.make_rotation(phi=0.0))
        scan = inspect_sequence(seq, Path('step.py'))
        times, amplitudes = zip(*scan['waves'][1], strict=True)
        self.assertEqual(times, (0, 0, 1, 1))
        self.assertEqual(amplitudes[1], amplitudes[2])
        self.assertGreater(amplitudes[1], 0)
        self.assertIsNone(scan['blocks'][0]['stats']['gx'][1])

    def test_nonfinite(self) -> None:
        """An invalid gradient still returns the checker's issue in valid JSON."""
        code = """
import mr1.seq as mr
seq = mr.Sequence()
grad = mr.make_trapezoid('x', flat_area=10, flat_time=1e-3)
grad.amplitude.fill_(float('nan'))
seq.add_block(grad)
"""
        scan = run({'files': {'bad.py': code}, 'entry': 'bad.py'})
        self.assertTrue(any('not finite' in issue['message'] for issue in scan['issues']))
        self.assertFalse(scan['waves'][1])
        self.assertIsNone(scan['source'])

    def test_cancel(self) -> None:
        """A cancelled worker must stop before a long script returns."""
        from threading import Event

        cancel = Event()
        cancel.set()
        with self.assertRaisesRegex(ValueError, 'Cancelled'):
            run({'files': {'slow.py': 'import time; time.sleep(10)'}, 'entry': 'slow.py'}, cancel)
