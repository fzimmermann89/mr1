# MR1 Sequence Player

Play a Python sequence or Pulseq file beside the editor. The Python process runs on the VS Code workspace host using the selected interpreter. No web server is required.

![Radial FLASH in VS Code with the trajectory and spin probe](screenshots/player.png)

## Try it

1. [Download mr1-player.vsix](https://github.com/fzimmermann89/mr1/releases/latest/download/mr1-player.vsix) and run **Extensions: Install from VSIX…** in VS Code.
2. Select your environment with **Python: Select Interpreter** or set `mr1.python`. On Windows, create one with `py -3.12 -m venv .venv`. The first play offers to install the bundled `mrone[ai]` wheel and fetch dependencies with pip. To install later, run **MR1: Install Matching Python Package**.
3. Run **MR1: Open Radial Example**, save the script as a Python file and press **Ctrl+Alt+Enter** (macOS **Cmd+Option+Enter**). The pulse icon runs the same command.

**Play saves and executes the current Python file with your account's permissions. Only run trusted files.** Define an `mr1.seq.Sequence` named `seq` or `sequence` at module scope. The script runs as `__main__` in its own directory. Imported modules come from disk. Save helper files before playing. A `.seq` file opens directly.

## Debug a sequence

- Drag through the waveforms. Hover a lane to inspect RF, gradient amplitude and slew, ADC samples and k-space, or spin values. Scroll to zoom or Shift+scroll to pan. In the overview, drag either edge to zoom, drag the middle to pan, or click outside to recenter. Click a trajectory sample to seek.
- **Shift-drag** a time interval or press **M** at each endpoint. Drag either marker to adjust it. Snapping targets block edges, RF centers and ADC midpoints. Hold **Alt** while dragging for free placement. Click **Δt** to zoom, **Esc** to clear. The ruler shows physical gradient area M₀ (x, y, z) in 1/m. Hover for M₁ about marker A in ms/m. Both ignore RF sign changes.
- Drag a divider to resize the plots or double-click to reset. With a divider focused, use the arrow keys or Home and End.
- In the player use **Space** to play, **← / →** for blocks, **R / A** for the next RF or ADC and **Shift** to go backwards. **F** fits the sequence. In the source editor press **Ctrl+Alt+M** (macOS **Cmd+Option+M**), then Space or an arrow.
- Click the block ruler or press **B** to stop on a block. **…** also offers breakpoints, playback speed, zoom and the block definition when available. Enabled, unconditional VS Code source breakpoints also stop playback on matching blocks. Click a source link to see the construction site. Mapping is best effort for copied or reused blocks.
- On RF blocks, toggle **Before RF / After RF**. Click the spin position to change coordinates, off-resonance, T1 and T2. This is one stationary spin at equilibrium initially. MR1 applies the shaped rotation at the RF center. Free precession and relaxation act between centers. Between samples the probe integrates the gradients and applies relaxation and off-resonance up to the cursor.
- Switch **Spin probe** to **PDG states** to see retained pathways after the last RF center. Expand a row for k, τ and links to parent states. Highlighted F states contribute to readout. The probe uses one reference voxel from a 64 × 64 × 1 grid with your spin settings. It is independent of the simulation preset.
- For a live Python value, pause the Python debugger with a breakpoint and run **MR1: Inspect Paused Sequence**. This explicitly writes a temporary Pulseq snapshot of `seq` or `sequence` in the selected frame. The debugger and extension must share a filesystem. Snapshots need to be Pulseq-serializable and have no source links.

Play again to apply edits, or enable **MR1: Replay On Save** (`mr1.replayOnSave`) in User Settings. This runs Python when you save the sequence or a workspace helper. If you're viewing a reconstruction, replay also simulates fresh data and repeats that reconstruction with the same settings. MCP `play` leaves reconstruction to the agent.

Replay keeps PyTorch and MR2 loaded. Close the player for a fresh interpreter. Block stops keep their numeric index, so check them after inserting blocks. Script output and tracebacks appear in the MR1 output channel.

## Reconstruction

Choose a [simulation](simulations/) and reconstruction method, then click **Simulate**. Change the method and click **Reconstruct** to reuse k-space. Replay, changing the simulation or editing its Python files triggers a fresh acquisition.

Choose a geometric phantom, uniform disc, line pairs, diffusion, flow, translation or B₀/B₁ variation. For BrainWeb, choose **Download BrainWeb subject** after the Python package installs or run **MR1: Download BrainWeb Subject** later. This caches one subject on the workspace host (up to 630 MB on disk) and reuses existing MR2 data. **Edit in Python** beside the simulation saves a copy in `.mr1/simulations/` (configurable via `mr1.simulationFolder`). Define `simulate(seq)` returning MR2 KData and a 2D reference tensor.

**Edit in Python** beside the reconstruction opens a saved file or copies the built-in function with its default parameters.

```python
from mr2.algorithms.reconstruction import DirectReconstruction
from mr2.data import IData, KData


def reconstruct(kdata: KData) -> IData:
    recon = DirectReconstruction(kdata, csm=None)
    return recon.to(kdata.data.device)(kdata)
```

The player passes a fresh copy of the simulated MR2 KData to each run. Custom scripts can use autograd and import sibling files such as `_helpers.py`. Files starting with `_` stay out of the menu. Return MR2 IData or a torch tensor ending in (y, x). Save your functions in `.mr1/reconstructions/` or set `mr1.reconstructionFolder` to a shared directory. Set `mr1.reconstruction` to a solver ID or filename to choose a default.

The nine built-ins are plain [MR2 reconstruction functions](reconstructions/) (mrtwo ≥ 0.261213). Repeat runs and replay keep the displayed solver options, including MCP overrides. Switching methods restores defaults.

- Direct, iterative SENSE, TV, TGV and wavelet work with the radial example.
- GRAPPA needs Cartesian calibration lines. Low rank and quantitative mapping need multiple frames. Supply acquisition times in milliseconds for mapping.
- SNRAware uses 64 × 64 images and downloads pretrained weights on first use.

The built-ins use a single coil and run on CUDA when available, otherwise CPU. The viewer displays up to 64 independently normalized 2D magnitude frames and the first frame of k-space. Hover over the reconstruction for its original peak magnitude. Limits are 50,000 blocks and 500,000 ADC samples.

## Share the player with Codex or Claude Code

Run **MR1: Connect AI** in a trusted folder. Choose **Set up Codex** to add MR1 to the project's `.codex/config.toml`, or **Copy Claude command** and run it in the project terminal. Restart the client after setup. Run **Connect AI** again when you reopen VS Code.

The client and player must run on the same host. The adapter uses `mrone[ai]` in the selected Python environment or falls back to `uv`. Keep machine-specific paths local. **Only connect a trusted agent.** It can run saved workspace scripts with your permissions. **MR1: Disconnect AI** stops new requests.

Try asking *“Play radial.py, measure the first two RF centers, then show me the fifth readout and explain what I should check.”*

- `play` runs a saved workspace file. All other tools share the loaded sequence, including paused snapshots.
- `get_state`, `find_blocks` and `inspect_block` read the current view, events, source lines, gradients and ADC trajectory.
- `focus` selects a view, block, ADC sample and trajectory plane with an optional note. `seek` and `zoom` navigate by time.
- `measure`, `probe` and `reconstruct` display results by default. Pass `show=false` for background queries.
- `inspect_states(block=12)` opens the PDG inspector. Pass `show=False` to query it in the background.
- `list_simulations` lists presets and saved scripts. Try `reconstruct(simulation="flow")`.
- `list_reconstructions` lists solver IDs, options and saved files. Try `reconstruct(method="tv", options={"iterations": 12})` or `reconstruct(method="radial_tv.py")`.
- `read_reconstruction(frame=2, show=True)` selects and returns the third frame of the displayed result without rerunning. Background runs return one frame and leave the displayed result unchanged.

Block and sample indices start at zero. The player uses milliseconds. In Python, `seq.timing().interval(0, 5, 'rf_center', 'rf_center')` returns seconds. The ADC midpoint can differ from the k-space origin.

## Development

Run `python -m pytest vscode/` and `node --test vscode/test_agent.js` from the repository root. Package from this directory with `npx --yes @vscode/vsce@4.1.1 package --no-dependencies`. The extension uses plain JavaScript with no build step.
