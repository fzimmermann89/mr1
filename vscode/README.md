# MR1 Sequence Player

Play a Python sequence or Pulseq file beside the editor. The Python process runs on the VS Code workspace host using the selected interpreter. No web server is required.

![Radial FLASH in VS Code with the trajectory and spin probe](screenshots/player.png)

## Try it

1. Install the VSIX in VS Code. For development, open this folder in VS Code and press F5.
2. Select a Python environment with this checkout of MR1 installed. Alternatively set `mr1.python` to the interpreter path.
3. Run **MR1: Open Radial Example**, save the script as a Python file and press **Ctrl+Alt+Enter** (macOS **Cmd+Option+Enter**). The circled play icon runs the same command.

**Play saves and executes the current Python file with your account's permissions. Only run trusted files.** Define an `mr1.seq.Sequence` named `seq` or `sequence` at module scope. The script runs as `__main__` in its own directory. Imported modules come from disk. Save helper files before playing. A `.seq` file opens directly.

## Debug a sequence

- Drag through the waveforms. The gutter reads the cursor value. Wheel to zoom, Shift+wheel to pan, or drag the overview. Click a trajectory sample to seek.
- Drag a divider to resize the plots or double-click to reset. With a divider focused, use the arrow keys or Home and End.
- In the player use **Space** to play, **← / →** for blocks, **R / A** for the next RF or ADC and **Shift** to go backwards. **F** fits the sequence. In the source editor press **Ctrl+Alt+M** (macOS **Cmd+Option+M**), then Space or an arrow.
- Click the block ruler or press **B** to stop on a block. Enabled, unconditional VS Code source breakpoints also stop playback on matching blocks. Click a source link to see the construction site. Mapping is best effort for copied or reused blocks.
- On RF blocks, toggle **Before RF / After RF**. Click the spin position to change coordinates, off-resonance, T1 and T2. This is one stationary spin at equilibrium initially. MR1 applies the shaped rotation at the RF center. Free precession and relaxation act between centers. Readings are sampled at block boundaries, RF centers, ADC samples and a regular time grid. Hover over the vector for its sample time.
- For a live Python value, pause the Python debugger with a breakpoint and run **MR1: Inspect Paused Sequence**. This explicitly writes a temporary Pulseq snapshot of `seq` or `sequence` in the selected frame. The debugger and extension must share a filesystem. Snapshots need to be Pulseq-serializable and have no source links.
- **Reconstruction** simulates a 64 × 64 density phantom over the defined FOV on CUDA when available, otherwise CPU. T1 is 0.45 + density seconds and T2 is 0.04 + 0.07 × density seconds. MR2 applies direct reconstruction with Voronoi density compensation. The trajectory determines the output matrix. Reconstruction supports one 2D acquisition. The player accepts up to 50,000 blocks and 500,000 ADC samples per preview.

Play again to apply edits. Block stops keep their numeric index, so check them after inserting blocks. Close the player to stop its Python process. The MR1 output channel includes script output and tracebacks.

## Development

Run `python -m pytest vscode/` from the repository root. Package from this directory with `npx @vscode/vsce package --no-dependencies`. The extension uses plain JavaScript with no build step.
