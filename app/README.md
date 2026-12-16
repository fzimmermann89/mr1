# MR1 sequence studio

A browser editor and viewer for native `mr1.seq` projects and Pulseq files. Monaco provides the VS Code editor, Pyright supplies Python language features, and a local Python worker runs MR1 simulation and MR2 reconstruction.

![Radial FLASH with block 6 selected and its ADC samples highlighted](screenshots/sequence.png)

[Python API, HTTP endpoints and MCP setup](API.md)

## Start

Use Python 3.12, Rust, Node.js 20+ and npm. From the repository root with your Python environment activated, run

```sh
uv pip install -e . ruff
npm --prefix app ci
npm --prefix app run build
python app/server.py
```

Open the printed URL (normally `http://127.0.0.1:8000/`) and sign in as **mr1** with the randomly generated password printed at launch. Set `MR1_STUDIO_PASSWORD` before starting the server to supply your own password instead. Keep launch output private. Use `--port 8001` to change the default port.

In T3 Code, open the browser panel for this thread and use the environment port for the server, e.g. `http://localhost:8080/` with `--port 8080`. Keep using the same hostname and port to see the same saved drafts and login session.

The sign-in page exchanges HTTP Basic credentials for an eight-hour session. The server keeps sessions in memory and checks an additional request token for API calls. **Files → Sign out** revokes the browser session. Restarting the server revokes all sessions. Signing out leaves local drafts in the browser profile. Use a private browser profile on shared machines.

![Studio sign-in page](screenshots/login.png)

**Only run trusted projects.** Scripts and imported modules have your account's filesystem, environment and network access. The temporary working directory isolates successive runs but provides no sandbox. The server defaults to loopback.

### Network access

On a trusted private network, use the server’s DNS name or IPv4 address and a matching certificate trusted by clients.

```sh
python app/server.py --host studio.example --port 8443 --cert fullchain.pem --key privkey.pem
```

Open `https://studio.example:8443` or set `MR1_STUDIO_URL` to that URL for Python and MCP. Use the generated password or a random one of at least 16 characters. Keep the port off the public internet.

## Edit a sequence

The starter opens an editable copy of `radial_flash.py`. Change `flip_angle` in the `if __name__ == "__main__":` section at the bottom and press Ctrl+Enter or Cmd+Enter. Scroll up to read or edit the function.

- **Library** searches the sequence functions in this checkout's [MR1 library](../docs/library.md). Select a name to open the library file exactly as written and run it in isolation from your other files. The main section uses smaller preview settings for some parameters. Importing the file from another script skips that section. Your edits stay in the workspace. Reopening an edited example creates a fresh numbered copy.
- **Files → Open files** accepts one or more `.py` or `.seq` files. Files share one flat temporary directory, so sibling imports work. Each run starts a new Python interpreter. Assign an `mr1.seq.Sequence` to `seq` or `sequence`, or write a single `.seq` in the working directory.
- Pyright provides completion (Ctrl+Space), signature help, hover documentation, inline diagnostics and go-to-definition across workspace files and MR1. Ctrl-click or Cmd-click an import or function, press F12, or place the cursor on a name and tap **Go to definition** (`</>`). Definitions in the example itself remain editable. Imported MR1 sources open read-only at the definition. **Back** retraces jumps and **×** returns to the editable file. Looking at library definitions leaves the run target and plots unchanged.
- With the editor focused on Windows, use Ctrl+O to open files, Ctrl+F to find, Ctrl+Z to undo, Ctrl+Y to redo, and Tab or Shift+Tab to indent or outdent.
- **Save** or Ctrl/Cmd+S formats the active Python buffer with Ruff. Background draft storage preserves exactly what you typed. Browser storage is specific to the host and port. Download a file or the workspace ZIP to keep a backup.
- Opening a file replaces a matching tab. Undo the replacement in that tab with Ctrl+Z. **Files → Restore last removed file** recovers the most recent removal until you reload.
- **Run** checks the active tab. With multiple files open, choose **Files → Pin as run target** to keep running one script while editing its helpers. Edited and imported Python runs immediately when you select Run or Simulate. Only run code you trust. The console shows output and tracebacks. **Files → Export .seq** downloads the inspected sequence.

![Definition of radial_flash_kernel in the read-only library viewer](screenshots/source.png)

## Inspect and simulate

Hover for channel values, scroll or pinch to zoom, and drag the timeline or overview to pan. Click a block to see its labels, ADC dwell, gradient peaks and slew rates. Selecting a trajectory sample jumps back to its readout. Block indices match MR1's zero-based indexing. The ADC view includes noise and navigator acquisitions. TE and TR appear when supplied as scalar definitions.

MR1 checks timing and gradient limits with `seq.check(interpreter=None)`. The checks use the sequence system settings or defaults for imported files. The viewer reports RF magnitude in Hz, physical gradients in mT/m, and ADC positions in cycles/m. Lane values show absolute peaks until you hover. Check failures appear in the console and disable simulation and export.

**Simulation → Simulate** runs a single-slice phantom. It reuses the inspected sequence when current and checks edited code first when needed. Previous results stay visible and are marked until updated. Simulation and reconstruction use CUDA when available and otherwise run on the CPU. The viewer reports the device and elapsed time. The grid setting controls phantom sampling over the sequence FOV. The acquired trajectory determines the reconstructed matrix. MR2 applies its default trajectory-based Voronoi density compensation with a single receiver. The viewer shows normalized magnitude, proton density and log-scaled signal by readout and sample. Tap any image to enlarge it and tap again to restore the grid.

![MR2 direct reconstruction alongside the input phantom and simulated signal](screenshots/simulation.png)

## Phones

<img src="screenshots/library.png" width="30%" alt="MR1 library on a phone"> <img src="screenshots/phone.png" width="30%" alt="Phone sequence viewer"> <img src="screenshots/spiral.png" width="30%" alt="Spiral reconstruction on a phone">

Use **Code**, **Sequence** and **Simulation** to switch views. In the Sequence view, switch between the trajectory and the selected block below the overview.

For a phone on a different device, use a private SSH tunnel with the same local and remote port, e.g. `ssh -N -L 8000:127.0.0.1:8000 user@host` in an SSH client on the phone. Open the loopback URL in the phone browser and sign in.

## Limits and development

Inspection works across the library. Reconstruction requires a valid FOV definition in metres and a single 2D acquisition that MR1 and MR2 can process. Multi-contrast and 3D examples are intended for inspection. Large sequences can take considerable memory because waveform and trajectory arrays are sent to the browser. The server accepts up to 64 files and 32 MiB per request, with a 180-second worker timeout.

Rebuild after editing the client with `npm --prefix app run build`. Run the app tests from the repository root with `python -m unittest discover -s app -v`.

The editor workflow draws on [pulseqeditor](https://github.com/fzimmermann89/pulseqeditor). The palette, Geist typography, segmented controls and tiled viewer follow [MRui](https://github.com/fzimmermann89/mrui).
