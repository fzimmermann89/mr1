"""Read the sequence library directly from this checkout."""

from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / 'src/mr1/library'


def examples() -> dict:
    """Serve the original files, using their module summaries as display labels."""
    entries = {}
    for path in sorted(LIBRARY.glob('[a-z]*.py')):
        code = path.read_text(encoding='utf-8')
        title = next((line.strip('".') for line in code.splitlines() if line.startswith('"""')), path.stem)
        entries[path.stem] = {'title': title, 'code': code}
    return entries
