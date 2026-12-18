# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp>=1.12,<2"]
# ///
"""Stdio MCP adapter for a single VS Code workspace. No MR1 environment needed here."""

import base64
import json
import socket
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP, Image

mcp = FastMCP('MR1 Player')


def request(action: str, **args) -> dict:
    """Read the current connection on each call so reopening VS Code needs no client restart."""
    try:
        session = json.loads(Path(__file__).with_name('session.json').read_text(encoding='utf-8'))
        with socket.create_connection(('127.0.0.1', session['port']), timeout=180) as sock:
            message = {'token': session['token'], 'action': action, 'args': args}
            sock.sendall(json.dumps(message).encode() + b'\n')
            with sock.makefile('rb') as stream:
                reply = json.loads(stream.readline())
    except (OSError, ValueError) as error:
        raise RuntimeError('Check the player and run MR1: Connect AI in VS Code.') from error
    if 'error' in reply:
        raise RuntimeError(reply['error'])
    return reply['result']


@mcp.tool()
def play(file: str) -> dict:
    """Open a saved workspace .seq or execute a trusted .py with user permissions. Replay after editing any source."""
    return request('play', file=file)


@mcp.tool()
def get_state() -> dict:
    """Read the live player selection, timing checks, zoom and spin without changing the view."""
    return request('state')


@mcp.tool()
def inspect_block(block: int | None = None, offset: int = 0) -> dict:
    """Inspect a zero-based block (default current). Up to 256 points per channel from offset.

    Waveforms use block-local ms and mT/m or RF magnitude in Hz. ADC times are absolute ms.
    Trajectory is [kx, ky, kz] in 1/m. Gradient summaries cover the entire block.
    """
    return request('inspect', block=block, offset=offset)


@mcp.tool()
def find_blocks(
    event: Literal['any', 'RF', 'ADC', 'Gx', 'Gy', 'Gz', 'issue'] = 'any',
    label: str = '',
    start: int = 0,
    limit: int = 10,
) -> dict:
    """Find events or issues and source lines from block start inclusive. Optional exact label, e.g. LIN 4."""
    return request('find', event=event, label=label, start=start, limit=limit)


Landmark = Literal['start', 'end', 'rf_center', 'adc_center']


@mcp.tool()
def measure(
    first: int, last: int, from_event: Landmark = 'start', to_event: Landmark = 'start', show: bool = True
) -> dict:
    """Measure signed Δt (ms), M0 (1/m) and M1 (ms/m) about the first marker, in xyz order.

    Physical gradients only, without RF sign changes. ADC center is the midpoint of the readout.
    """
    return request('measure', show=show, first=first, last=last, from_event=from_event, to_event=to_event)


@mcp.tool()
def focus(
    view: Literal['sequence', 'reconstruction'] = 'sequence',
    block: int | None = None,
    sample: int | None = None,
    plane: Literal['xy', 'xz', 'yz'] | None = None,
    context: int = 1,
    note: str = '',
) -> dict:
    """Show the user a view, optionally framing a block with context on both sides and a short note.

    Sample is zero-based within the chosen ADC block. Reconstruction reopens the existing result.
    """
    if not 0 <= context <= 100 or len(note) > 240:
        raise ValueError('Use 0–100 surrounding blocks and at most 240 characters.')
    if view == 'reconstruction' and (block is not None or sample is not None or plane is not None):
        raise ValueError('Block, sample and plane apply only to the sequence view.')
    return request('focus', view=view, block=block, sample=sample, plane=plane, context=context, note=note)


@mcp.tool()
def seek(block: int | None = None, time_ms: float | None = None, before_rf: bool = False) -> dict:
    """Show one zero-based block or absolute time. Use before_rf on an RF block for its pre-pulse spin."""
    return request('seek', block=block, time=time_ms, before=before_rf)


@mcp.tool()
def zoom(start_ms: float, end_ms: float) -> dict:
    """Show a specific time range on the waveform timeline."""
    return request('zoom', start=start_ms, end=end_ms)


@mcp.tool()
def probe(
    x: float = 0, y: float = 0, z: float = 0, offset: float = 0, t1: float = 1000, t2: float = 80, show: bool = True
) -> dict:
    """Sample a spin at the playhead (mm, Hz, ms). Set show=False to leave the displayed probe unchanged."""
    if t1 <= 0 or t2 <= 0:
        raise ValueError('T1 and T2 must be positive.')
    return request('probe', settings={'xyz': [x, y, z], 'offset': offset, 't1': t1, 't2': t2}, show=show)


@mcp.tool()
def inspect_states(block: int | None = None, show: bool = True) -> dict:
    """Inspect retained PDG coefficients at the latest RF center, or after the named block's RF.

    Uses the probe tissue and position, not the reconstruction phantom. Returns F/Z amplitudes,
    phases, k in xyz order, τ, measured flags and incoming RF edges. Layer 0 is equilibrium.
    """
    return request('states', block=block, show=show)


@mcp.tool()
def list_simulations() -> dict:
    """List available simulation IDs and saved Python simulations."""
    return request('simulations')


@mcp.tool()
def list_reconstructions() -> dict:
    """List available solver IDs and settings, including saved workspace Python reconstructions."""
    return request('methods')


def preview(result: dict) -> list:
    """Pair a normalized image with its original magnitude scale."""
    image = Image(data=base64.b64decode(result.pop('image')), format='png')
    return [json.dumps(result), image]


@mcp.tool()
def reconstruct(
    show: bool = True,
    method: str | None = None,
    options: dict | None = None,
    frame: int = 0,
    simulation: str | None = None,
) -> list:
    """Run a solver on shared k-space and return a zero-based frame. Omit method to use current settings.

    See list_simulations and list_reconstructions for available IDs and options. Saved .py files execute trusted Python.
    With show=False only the requested frame is returned. The player keeps its previous result.
    """
    if frame < 0:
        raise ValueError('Frame numbers start at zero.')
    return preview(request('simulate', show=show, method=method, options=options, frame=frame, simulation=simulation))


@mcp.tool()
def read_reconstruction(frame: int | None = None, show: bool = False) -> list:
    """Read the player’s displayed result without rerunning. Set show=True to select the requested frame."""
    return preview(request('image', frame=frame, show=show))


if __name__ == '__main__':
    mcp.run()
