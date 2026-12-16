"""Integration checks for the sequence catalog and Python editor services."""

import unittest

from catalog import LIBRARY, examples
from language import language


class EditorTest(unittest.TestCase):
    """Check editor services independently of Monaco."""

    def test_examples(self) -> None:
        """Every example matches its library file byte for byte."""
        from mr1 import library

        entries = examples()
        self.assertEqual(set(entries), set(library.__all__))
        for name, entry in entries.items():
            with self.subTest(name=name):
                self.assertEqual(entry['code'].encode(), (LIBRARY / f'{name}.py').read_bytes())

    def test_pyright(self) -> None:
        """Resolve MR1 and a sibling module, then analyze an unsaved change."""
        files = {
            'settings.py': 'flip = 12\n',
            'scan.py': (
                'from settings import flip\n'
                'from mr1.library import radial_flash\nseq = radial_flash(flip_angle=flip)\nseq.\n'
            ),
        }

        def query(method: str, line: int = 0, character: int = 0) -> dict:
            return language(
                {
                    'files': files,
                    'entry': 'scan.py',
                    'method': method,
                    'position': {'line': line, 'character': character},
                }
            )['result']

        self.assertIn('n_spokes', query('hover', 2, 9)['contents']['value'])
        self.assertEqual(query('definition', 2, 31)[0]['name'], 'settings.py')
        self.assertIn('check_timing', [item['label'] for item in query('completion', 3, 4)['items']])
        self.assertTrue(any(d['severity'] == 1 for d in query('diagnostics')))
        files['scan.py'] = files['scan.py'].replace('seq.\n', 'seq.check_timing()\n')
        self.assertFalse(any(d['severity'] == 1 for d in query('diagnostics')))
        files['settings.py'] = 'flip = "invalid"\n'
        self.assertTrue(any(d['severity'] == 1 for d in query('diagnostics')))

        files['params.py'] = files.pop('settings.py')
        files['scan.py'] = files['scan.py'].replace('from settings', 'from params')
        self.assertEqual(query('definition', 2, 31)[0]['name'], 'params.py')

    def test_library_definitions(self) -> None:
        """Resolve imports, calls and nested references without exposing unrelated files."""
        files = {'radial_flash.py': 'from mr1.library import radial_flash\nseq = radial_flash()\nimport os\n'}

        def definition(entry: str, line: int, column: int) -> list:
            return language(
                {
                    'method': 'definition',
                    'files': files,
                    'entry': entry,
                    'position': {'line': line, 'character': column},
                }
            )['result']

        entry = 'radial_flash.py'
        self.assertEqual(definition(entry, 0, 10)[0]['name'], 'mr1/library/__init__.py')
        location = definition(entry, 1, 10)[0]
        self.assertEqual(location, definition(entry, 0, 30)[0])
        self.assertEqual(location['name'], 'mr1/library/radial_flash.py')
        lines = location['source'].splitlines()
        self.assertIn('def radial_flash(', lines[location['range']['start']['line']])
        line = next(i for i, text in enumerate(lines) if 'import radial_flash_kernel' in text)
        nested = definition(location['name'], line, lines[line].index('radial_flash_kernel'))
        self.assertEqual(nested[0]['name'], 'mr1/library/parts/radial.py')
        self.assertEqual(definition(entry, 2, 8), [])
        with self.assertRaises(ValueError):
            definition('mr1/../../app/server.py', 0, 0)

    def test_format(self) -> None:
        """Ruff formats the selected file and rejects invalid syntax."""
        payload = {'files': {'scan.py': 'flip=   10'}, 'entry': 'scan.py', 'method': 'format'}
        self.assertEqual(language(payload)['result'], 'flip = 10\n')
        with self.assertRaises(ValueError):
            language({**payload, 'files': {'scan.py': 'flip = ('}})

    def test_pyright_restart(self) -> None:
        """A terminated language server releases its files and accepts new buffers."""
        import language as service

        request = {'files': {'scan.py': 'x = 1'}, 'entry': 'scan.py', 'method': 'diagnostics'}
        service.language(request)
        previous = service._session
        self.assertIsNotNone(previous)
        previous.process.kill()
        previous.process.wait(timeout=5)
        self.assertEqual(service.language(request)['result'], [])
        self.assertFalse(previous.root.exists())
