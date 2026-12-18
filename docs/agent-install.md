# Install MR1 for a coding agent

Run the commands for the workspace host in the user's project folder. Use an existing
project environment if suitable. Otherwise create `.venv` as shown below. The agent,
Python and the VS Code extension must run on the same host.

Install [VS Code](https://code.visualstudio.com/download) and check that
[`code --version`](https://code.visualstudio.com/docs/configure/command-line) works.
Use [Python 3.12](https://www.python.org/downloads/) and one signed-in client,
[Codex](https://marketplace.visualstudio.com/items?itemName=openai.chatgpt) or
[Claude Code](https://code.claude.com/docs/en/setup).

## Windows x64 · PowerShell

```powershell
py -3.12 -m venv .venv
$vsix = Join-Path $env:TEMP "mr1-$([guid]::NewGuid()).vsix"
Invoke-WebRequest https://github.com/fzimmermann89/mr1/releases/latest/download/mr1-player.vsix -OutFile $vsix
code --install-extension ms-python.python
code --install-extension $vsix
code .
```

## Linux x64 or ARM64 · Bash

On Ubuntu, install `python3-venv` and `curl` if missing.

```bash
python3 -m venv .venv
vsix="$(mktemp -d)/mr1-player.vsix"
curl -fL https://github.com/fzimmermann89/mr1/releases/latest/download/mr1-player.vsix -o "$vsix"
code --install-extension ms-python.python
code --install-extension "$vsix"
code .
```

## macOS Apple silicon · zsh

If `code` is missing, run **Shell Command: Install 'code' command in PATH** in the
VS Code Command Palette and reopen the terminal.

```zsh
python3.12 -m venv .venv
vsix="$(mktemp -d)/mr1-player.vsix"
curl -fL https://github.com/fzimmermann89/mr1/releases/latest/download/mr1-player.vsix -o "$vsix"
code --install-extension ms-python.python
code --install-extension "$vsix"
code .
```

If the download fails, get the **mr1-player** artifact from a successful
[Release workflow run](https://github.com/fzimmermann89/mr1/actions/workflows/release.yml).
Extract the ZIP and use **Extensions: Install from VSIX…** on `mr1-player.vsix`.

## Finish in VS Code

Ask the user to run these Command Palette actions if you cannot operate VS Code.
Only connect a trusted agent. It can execute saved scripts with the user's permissions.

1. Run **Python: Select Interpreter** and choose the project environment. An explicit
   `mr1.python` setting takes precedence. For NVIDIA acceleration, install matching
   [PyTorch and torchvision](https://pytorch.org/get-started/locally/) there first.
2. Run **MR1: Install Matching Python Package**. The VSIX bundles the matching
   `mrone[ai]` wheel. Pip fetches MR2, PyTorch and MCP dependencies. No Rust build is needed.
3. Run **MR1: Open Radial Example** and save it as `radial.py` in the project.
4. Run **MR1: Connect AI** in the trusted folder. For Codex choose **Set up Codex**
   and keep the generated `.codex/config.toml` changes local. For Claude Code choose
   **Copy Claude command** and run it in the project terminal. Restart the client.

## Verify the connection

Call `play(file="radial.py")`, then `get_state()`. Confirm that the player shows the
same sequence beside the editor. Call `reconstruct(show=True)` to check the phantom
image. See the [player guide](../vscode/README.md#share-the-player-with-codex-or-claude-code)
for tool details. Run **MR1: Connect AI** again after reopening VS Code.
