# MR1 Sequence Player

Play a Python sequence or Pulseq file beside the editor. The Python process runs on the VS Code workspace host using the selected interpreter. No web server is required.

![Radial FLASH in VS Code with the trajectory and spin probe](screenshots/player.png)

## Try it

1. Download the `mr1-player` artifact from a [Build VS Code extension](https://github.com/fzimmermann89/mr1/actions/workflows/vscode.yml) run, unzip it and run **Extensions: Install from VSIX…** in VS Code. For development, open this folder in VS Code and press F5.
2. Select a Python environment with this checkout of MR1 installed. Alternatively set `mr1.python` to the interpreter path.
3. Run **MR1: Open Radial Example**, save the script as a Python file and press **Ctrl+Alt+Enter** (macOS **Cmd+Option+Enter**). The circled play icon runs the same command.

**Play saves and executes the current Python file with your account's permissions. Only run trusted files.** Define an `mr1.seq.Sequence` named `seq` or `sequence` at module scope. The script runs as `__main__` in its own directory. Imported modules come from disk. Save helper files before playing. A `.seq` file opens directly.

## Debug a sequence

- Drag through the waveforms. The gutter reads the cursor value. Wheel to zoom, Shift+wheel to pan, or drag the overview. Click a trajectory sample to seek.
- **Shift-drag** a time interval or press **M** at each endpoint. Drag either marker to adjust it. Snapping targets block edges, RF centers and ADC midpoints. Hold **Alt** while dragging for free placement. Click **Δt** to zoom, **Esc** to clear. The ruler shows physical gradient area M₀ (x, y, z) in 1/m. Hover for M₁ about marker A in ms/m. Both ignore RF sign changes.
- Drag a divider to resize the plots or double-click to reset. With a divider focused, use the arrow keys or Home and End.
- In the player use **Space** to play, **← / →** for blocks, **R / A** for the next RF or ADC and **Shift** to go backwards. **F** fits the sequence. In the source editor press **Ctrl+Alt+M** (macOS **Cmd+Option+M**), then Space or an arrow.
- Click the block ruler or press **B** to stop on a block. Enabled, unconditional VS Code source breakpoints also stop playback on matching blocks. Click a source link to see the construction site. Mapping is best effort for copied or reused blocks.
- On RF blocks, toggle **Before RF / After RF**. Click the spin position to change coordinates, off-resonance, T1 and T2. This is one stationary spin at equilibrium initially. MR1 applies the shaped rotation at the RF center. Free precession and relaxation act between centers. Readings are sampled at block boundaries, RF centers, ADC samples and a regular time grid. Hover over the vector for its sample time.
- For a live Python value, pause the Python debugger with a breakpoint and run **MR1: Inspect Paused Sequence**. This explicitly writes a temporary Pulseq snapshot of `seq` or `sequence` in the selected frame. The debugger and extension must share a filesystem. Snapshots need to be Pulseq-serializable and have no source links.

Play again to apply sequence edits. Block stops keep their numeric index, so check them after inserting blocks. Close the player to stop its Python process. The MR1 output channel includes script output and tracebacks.

## Reconstruction

Choose a method and click **Simulate & reconstruct**. Subsequent runs reuse the same k-space until you replay the sequence. **Edit in Python** saves a built-in method as a new file or opens your existing one. Edit it, save, then click **Reconstruct**.

```python
from mr1_player_reco import run


def reconstruct(kdata):
    return run(kdata, 'tv', regularization=0.005, iterations=12)
```

The player provides `run` and passes a fresh copy of MR2 KData. You can also write your own function returning MR2 IData or a torch tensor ending in (y, x). Only run trusted files. Save them in `.mr1/reconstructions/` or set `mr1.reconstructionFolder` to a shared directory. Set `mr1.reconstruction` to a solver ID or filename to choose a default.

Direct and iterative SENSE work with MR2 alone. Install [MRui](https://github.com/fzimmermann89/mrui) in the selected interpreter for its full registry. GRAPPA needs Cartesian calibration lines. Low rank and quantitative mapping need multiple frames. SNRAware downloads weights on first use.

Previews use a single-coil 64 × 64 phantom over the defined FOV on CUDA when available, otherwise CPU. T1 is 0.45 + density seconds and T2 is 0.04 + 0.07 × density seconds. The viewer displays up to 64 independently normalized 2D magnitude frames and the first frame of k-space. Hover over the reconstruction for its original peak magnitude. Limits are 50,000 blocks and 500,000 ADC samples.

## Share the player with Codex or Claude Code

Run **MR1: Connect AI** in a trusted folder. Follow the **MR1 AI** output to configure your client once on the same host. The adapter uses `uv` and installs the MCP SDK separately from the sequence interpreter. Reconnect after reopening the window. **MR1: Disconnect AI** stops new requests.

**Only connect a trusted agent.** It can run saved Python files in the workspace with your permissions. This is a local connection with a per-session secret. Keep the generated paths local. No project configuration is changed automatically.

Try asking *“Play radial.py, measure the first two RF centers, then show me the fifth readout and explain what I should check.”*

- `play` runs a saved workspace file. All other tools share the loaded sequence, including paused snapshots.
- `get_state`, `find_blocks` and `inspect_block` read the current view, events, source lines, gradients and ADC trajectory.
- `focus` selects a view, block, ADC sample and trajectory plane with an optional note. `seek` and `zoom` navigate by time.
- `measure`, `probe` and `reconstruct` display results by default. Pass `show=false` for background queries.
- `list_reconstructions` lists solver IDs, options and saved files. Try `reconstruct(method="tv", options={"iterations": 12})` or `reconstruct(method="radial_tv.py")`.
- `read_reconstruction(frame=2, show=True)` selects and returns the third frame of the displayed result without rerunning. Background runs return one frame and leave the displayed result unchanged.

Block and sample indices start at zero. The player uses milliseconds. In Python, `seq.timing().interval(0, 5, 'rf_center', 'rf_center')` returns seconds. The ADC midpoint can differ from the k-space origin.

## Development

Run `python -m pytest vscode/` and `node --test vscode/test_agent.js` from the repository root. Package from this directory with `npx --yes @vscode/vsce@4.1.1 package --no-dependencies`. The extension uses plain JavaScript with no build step.
