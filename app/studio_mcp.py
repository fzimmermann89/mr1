# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=1.12,<2"]
# ///
"""Run with uv run app/studio_mcp.py. Uses the local authenticated studio over HTTP."""

import base64
import json

from mcp.server.fastmcp import FastMCP, Image
from studio import Studio

mcp = FastMCP('MR1 Studio')
studio = Studio()


@mcp.tool()
def library(name: str = '') -> dict[str, object]:
    """List MR1 examples, or get the full source of a named example without running it."""
    catalog = studio.library()
    if name:
        if name not in catalog:
            raise ValueError('Unknown example. Call library() to see available names.')
        return catalog[name]
    return {key: item['title'] for key, item in catalog.items()}


@mcp.tool()
def create_draft(text: str, name: str = 'scan.py', files: dict[str, str] | None = None) -> dict[str, object]:
    """Stage Python or Pulseq text and optional siblings without execution. Return a draft ID and editor URL."""
    return studio.draft(text, name, files)


@mcp.tool()
def inspect_sequence(draft: str, first_block: int = 0, count: int = 0) -> dict[str, object]:
    """Execute a trusted draft with the user's permissions. Report timing and issues, optionally up to 50 blocks."""
    if first_block < 0 or not 0 <= count <= 50:
        raise ValueError('Choose a nonnegative block index and 0 to 50 blocks.')
    scan = studio.inspect(draft)
    return {
        'duration_ms': scan['duration'],
        'timing_ms': scan['timing'],
        'block_count': len(scan['blocks']),
        'adc_samples': len(scan['adc']),
        'blocks': scan['blocks'][first_block : first_block + count],
        'issues': scan['issues'][:50],
        'issue_count': len(scan['issues']),
        'notes': scan['notes'],
        'log': scan['log'],
    }


@mcp.tool()
def simulate_and_reconstruct(draft: str, size: int = 64) -> list:
    """Execute trusted code with user permissions. MR1 simulation and MR2 direct reconstruction at grid 32/64/96/128."""
    result = studio.simulate(draft, size)
    images = [Image(data=base64.b64decode(result.pop(key)), format='png') for key in ('image', 'phantom', 'kspace')]
    return [json.dumps(result), 'Reconstruction', images[0], 'Phantom', images[1], 'Log signal', images[2]]


if __name__ == '__main__':
    mcp.run()
