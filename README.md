# mcpshare

[![Claude Code](https://img.shields.io/badge/Claude_Code-supported-blueviolet.svg)](#supported-formats)
[![Codex](https://img.shields.io/badge/Codex-supported-blueviolet.svg)](#supported-formats)
[![GitHub Copilot](https://img.shields.io/badge/GitHub_Copilot-supported-blueviolet.svg)](#supported-formats)
[![Gemini](https://img.shields.io/badge/Gemini-supported-blueviolet.svg)](#supported-formats)
[![Antigravity](https://img.shields.io/badge/Antigravity-supported-blueviolet.svg)](#supported-formats)
[![opencode](https://img.shields.io/badge/opencode-supported-blueviolet.svg)](#supported-formats)
[![VSCode](https://img.shields.io/badge/VSCode-supported-blueviolet.svg)](#supported-formats)

CLI tool to share MCP configuration between coding agents.

Synchronizes [Model Context Protocol](https://modelcontextprotocol.io/) server
definitions across **VSCode**, **GitHub Copilot CLI**, **Claude Code**,
**OpenAI Codex**, **Google Gemini CLI**, **Google Antigravity**, and **OpenCode**.

## Installation

Install `mcpshare` on macOS or Linux with [install.sh](install.sh):

```bash
curl -fsSL https://raw.githubusercontent.com/eggboy/mcpshare/main/install.sh | sh
```

The script runs under POSIX `sh` (`dash`, `busybox ash`, or `bash`) without
`git` or a preinstalled Python. If your machine has no `uv`, you need `curl`
plus `sha256sum` or `shasum`.

Pin a tag, branch, or commit SHA with `MCPSHARE_REF`:

```bash
curl -fsSL https://raw.githubusercontent.com/eggboy/mcpshare/main/install.sh | MCPSHARE_REF=<tag-or-sha> sh
```

Place `MCPSHARE_REF` before `sh` in the pipeline. Any variable before `curl`
stays inside `curl`'s environment, so `sh` cannot read it. This repository has
no release tags, so `MCPSHARE_REF` defaults to `main`.

Print options and environment variables without installing:

```bash
curl -fsSL https://raw.githubusercontent.com/eggboy/mcpshare/main/install.sh | sh -s -- --help
```

The script exits with code `2` on unknown options or extra arguments, including
`--version`.

### Behavior

The installer runs without `sudo`, prompts, or shell profile edits:

1. Checks `uname -s` for `Darwin` or `Linux`.
2. Searches `PATH`, `UV_INSTALL_DIR`, `UV_INSTALL_DIR/bin`, `XDG_BIN_HOME`,
   `XDG_DATA_HOME/../bin`, and `~/.local/bin` for an existing `uv` binary. If
   none exists, it downloads the pinned `uv` `0.14.0` installer from GitHub
   Releases over HTTPS (TLS 1.2+, 15s connect timeout, 120s max time, 2
   retries), verifies its SHA-256 digest against the value in
   [install.sh](install.sh), and runs it with `UV_NO_MODIFY_PATH=1`.
3. Runs `uv tool install --force --reinstall --python ">=3.11"` against the
   GitHub archive for `MCPSHARE_REF`. If your system lacks Python 3.11 or
   newer, `uv` downloads a managed Python.
4. Runs `mcpshare version` before printing the success line. If `PATH` omits
   the tool bin directory or another `mcpshare` binary precedes it, the script
   writes a warning to stderr and an `export PATH` line to stdout.

A cleanup trap removes the temporary installer file on exit, `SIGINT` (exit
`130`, prints `Interrupted.` to stderr), `SIGTERM` (exit `143`), and `SIGHUP`
(exit `129`).

> [!NOTE]
> Astral's `uv-installer.sh` tries `releases.astral.sh` before falling back to
> GitHub Releases and checks the archive's embedded SHA-256 if `sha256sum`
> exists. Without `sha256sum` (on macOS without GNU coreutils, for example), it
> skips that inner check.

### Environment variables

The script tests stdout and stderr TTY status on their own, so redirecting one
stream to a file keeps escape codes out of that file.

| Variable | Effect |
|----------|--------|
| `MCPSHARE_REF` | Git branch, tag, or commit SHA to install (default: `main`). |
| `UV_INSTALL_DIR` | Directory where you install or keep `uv`. |
| `UV_TOOL_DIR` | Directory where `uv` stores tool environments. |
| `UV_TOOL_BIN_DIR` | Directory where `uv` links the `mcpshare` executable. |
| `XDG_BIN_HOME` | Fallback directory to search for an existing `uv` binary. |
| `XDG_DATA_HOME` | Fallback base directory; the script checks `$XDG_DATA_HOME/../bin` for `uv`. |
| `TMPDIR` | Directory for the temporary `uv` installer script (default: `/tmp`). |
| `NO_COLOR` | Non-empty value disables ANSI colors on stdout and stderr. |
| `TERM` | Value `dumb` disables ANSI colors on stdout and stderr. |

### Upgrade and uninstall

Re-run the installer to fetch the latest `main` archive:

```bash
curl -fsSL https://raw.githubusercontent.com/eggboy/mcpshare/main/install.sh | sh
```

Remove `mcpshare` and its tool environment with `uv`:

```bash
uv tool uninstall mcpshare
```

`uv` and any uv-managed Python (about 125 MB) stay on disk after that command.
If no other tool on your machine uses `uv`, follow Astral's
[uv uninstallation guide](https://docs.astral.sh/uv/getting-started/installation/#uninstallation).

### Other install methods

Install from GitHub using `uv` and `git`:

```bash
uv tool install git+https://github.com/eggboy/mcpshare.git
```

Upgrade that install with `uv tool upgrade mcpshare`.

Install from a local clone:

```bash
git clone https://github.com/eggboy/mcpshare.git
cd mcpshare
uv tool install .
```

On Windows, run [install.sh](install.sh) inside WSL, or install `uv` and run:

```powershell
uv tool install "mcpshare @ https://github.com/eggboy/mcpshare/archive/refs/heads/main.tar.gz"
```

## Quick start

```bash
mcpshare init
mcpshare pull
mcpshare sync
mcpshare status
```

## Configuration

The config file lives at `~/.config/mcpshare/config.yaml`:

```yaml
source: /path/to/master          # directory for the canonical mcp.json
init-source:                     # tools (in priority order) that `mcpshare pull` reads from
  - vscode
  - copilot
mode: merge
targets:
  claude:
    path: ~/.claude
  vscode:
    path: ~/Library/Application Support/Code/User  # macOS; see docs for other OS
  copilot:
    path: ~/.copilot
  codex:
    path: ~/.codex
  gemini:
    path: ~/.gemini
  antigravity:
    path: ~/.gemini/config
  opencode:
    path: ~/.config/opencode
```

`init-source` controls which tools `mcpshare pull` collects server entries
from (and their order during conflict resolution). Any supported tool name
(`vscode`, `copilot`, `claude`, `codex`, `gemini`, `antigravity`, `opencode`)
can be listed. When omitted from an older `config.yaml`, it defaults to
`[vscode, copilot]`.

## How it works

1. **`mcpshare init`** – creates the config file and master directory.
2. **`mcpshare pull`** – pulls MCP server entries from the tools listed in
   `init-source` and merges them into the master `mcp.json` (collect only,
   does not write back to targets).
3. **`mcpshare sync`** – distributes the master `mcp.json` to all configured
   `targets`, converting to each tool's native format.
4. **`mcpshare status`** – shows the master servers, `init-source` list, and
   whether each target config file exists.

Typical workflow: `mcpshare pull` → `mcpshare sync`.

### Disabling servers

Disable state is tracked exclusively in `mcp.disabled.yaml`, colocated with
the master `mcp.json` in your `source` directory. The master itself never
carries a per-entry `disabled` flag — if you add one by hand, mcpshare
strips it on the next `pull` / `sync`. The same applies to any IDE-native
disable flag (Codex `enabled = false`, etc.) found in target files on read:
it is stripped, and disable state is re-derived from `mcp.disabled.yaml`
on the next `sync`.

This means the disabled list survives even when you delete and regenerate
`mcp.json`, and there is exactly one place to look — `mcp.disabled.yaml`.

```bash
mcpshare disable --servers <server>                     # disable in all IDEs
mcpshare disable --servers <server> --ide claude        # disable in one IDE only
mcpshare enable --servers <server>                      # re-enable in every IDE
mcpshare enable --servers <server> --ide claude         # re-enable in one IDE only
mcpshare status                                         # shows disabled lists
```

`mcp.disabled.yaml` format (top-level flat mapping, colocated with `mcp.json`):

```yaml
"*":                 # entries here are disabled in every configured IDE
  - workiq-mcp
claude:              # entries here are disabled only for Claude Code
  - filesystem
codex:
  - filesystem
```

> If you previously used `~/.config/mcpshare/disabled.yaml`, mcpshare moves
> it next to your master `mcp.json` automatically on the first load.

### How disable is applied per IDE

`sync` writes every master server to every configured IDE. For disabled
servers, mcpshare uses each IDE's **native** disable mechanism rather than
omitting the entry (so the server stays visible and can be re-enabled in the
tool's UI without round-tripping through `mcpshare enable`). Claude Code is
the exception: it has no global disable list, so disabled servers are left
out of its config.

| IDE | Native disable mechanism | What `sync` writes |
|-----|--------------------------|--------------------|
| Codex | `enabled = false` in the server's TOML block | Server written with `enabled = false` |
| Claude Code | None global (`/mcp` toggles are stored per project in `~/.claude.json`) | Server **omitted** from `mcpServers` in `~/.claude.json` |
| Copilot CLI | `disabledMcpServers: [...]` in `~/.copilot/settings.json` | Server in `mcp-config.json` **plus** name in `settings.json` array |
| Gemini CLI | `mcp.excluded: [...]` in `~/.gemini/settings.json` (security-grade blocklist) | Server in `mcpServers` **plus** name in `mcp.excluded` (same file) |
| Antigravity | `"disabled": true` per entry in `~/.gemini/config/mcp_config.json` | Server written with `"disabled": true` |
| OpenCode | `"enabled": false` per entry in `opencode.json` | Server written with `"enabled": false` |
| VSCode | None (UI-only per profile) | Server is always written enabled. `disable --ide vscode` is recorded but warns and is a no-op on sync. |

**Source of truth: mcpshare-owns.** On each `sync`, mcpshare *replaces*
the `disabledMcpServers` array in Copilot `settings.json` with its own
view (other settings.json keys are preserved). If you previously ran
`/mcp disable foo` natively inside Copilot, the next `sync` will
re-enable `foo` and log a warning telling you the exact `mcpshare disable`
command to run if you want to keep it disabled.

The same overwrite-with-mcpshare's-view rule applies to Gemini's
`mcp.excluded` array and to Codex/OpenCode's per-entry `enabled = false` —
all other keys in the target files are preserved.

### Sync semantics

Every target file is updated **atomically in place** (temp-file + fsync +
rename, writing through symlinks and preserving file permissions). Only the
MCP servers section is replaced, so removed servers cannot linger while
unrelated keys and sections — including VSCode's top-level `inputs` array,
Claude's state in `~/.claude.json`, Gemini/OpenCode settings, and non-MCP
TOML sections in Codex — are preserved. For Copilot, the
`disabledMcpServers` array in `settings.json` is also updated atomically in
place while preserving every other key. If an existing target file contains
malformed JSON or TOML, it is left untouched and skipped rather than
clobbered.

#### Claude Code

Claude Code reads user-scope MCP servers only from the top-level
`mcpServers` object in `~/.claude.json` (the same place
`claude mcp add --scope user` writes). The configured target stays
`~/.claude`, Claude's config dir; mcpshare resolves it the way Claude does,
so `~/.claude` maps to `~/.claude.json` and any other directory (as with
`CLAUDE_CONFIG_DIR`) maps to `<dir>/.claude.json`.

- Only `mcpServers` is replaced, atomically; the rest of `~/.claude.json`
  is Claude's own state and is left alone.
- Each entry gets `"type": "stdio"` or `"type": "http"`. Claude rejects a
  remote server without a type.
- Codex-only `tools` allow-lists are not written.
- Restart running Claude Code sessions after `sync` to pick up the change.

Versions before 0.17.1 wrote `~/.claude/mcp_servers.json` and a
`disabledMcpServers` array in `~/.claude/settings.json`. Claude reads
neither, so `sync` now deletes that file and removes that one key (other
`settings.json` keys are kept).

#### Antigravity

The Antigravity app, IDE, and CLI (`agy`) share one global file,
`~/.gemini/config/mcp_config.json`, so the target path is
`~/.gemini/config`. Older locations (`~/.gemini/antigravity/` and
`~/.gemini/antigravity-cli/`) are not written.

- Remote servers are written with `serverUrl`, the only key Antigravity
  accepts (`url` fails only when a tool is first called).
- No `type` field is written; Codex-only `tools` allow-lists are dropped.
- Disabled servers stay listed with `"disabled": true`, so they can be
  toggled from Antigravity's UI.
- After `sync`, click **Refresh** under Installed MCP Servers in the app,
  or reload from `/mcp` in `agy`.

### Conflict resolution on pull

When `mcpshare pull` finds the same server name across `init-source` tools
with **different** settings, it prompts you to pick one. Equivalent configs
are merged silently:

- Per-entry `disabled` / `enabled` flags are stripped before comparison (disable
  state is owned by `mcp.disabled.yaml`).
- VSCode `${env:VAR}` placeholders match their resolved environment values and
  are preserved so expanded secrets are not written back into `mcp.json`.
- Keys a tool's schema cannot store (such as Codex `tools` allow-lists in
  Claude/Antigravity/OpenCode) do not count as conflicts and are preserved.

Pass `--non-interactive` (or run without a TTY) to fall back to last-write-wins
(in `init-source` order) with a warning.

### Supported formats

| Tool | File | Top-level key | Notes |
|------|------|---------------|-------|
| Claude Code | `~/.claude.json` | `mcpServers` | Shared with Claude's state; only `mcpServers` is replaced. Adds `"type"`. Disabled servers omitted |
| VSCode | `mcp.json` | `servers` | Preserves top-level `inputs` and other keys. Adds `"type": "stdio"\|"http"`. No native disable |
| Copilot CLI | `mcp-config.json` | `mcpServers` | Preserves non-MCP keys. Adds `"type": "stdio"\|"http"`. Disable via `settings.json` |
| Codex | `config.toml` | `[mcp_servers.*]` | TOML; preserves non-MCP sections. Native `enabled = false` |
| Gemini CLI | `settings.json` | `mcpServers` | Preserves non-MCP settings. Disable via `mcp.excluded` (same file) |
| Antigravity | `~/.gemini/config/mcp_config.json` | `mcpServers` | `url` written as `serverUrl`; no `type`; Codex `tools` not written. Native `"disabled": true` per entry |
| OpenCode | `opencode.json` | `mcp` | Uses `command` array, `environment`. Native `"enabled": false` per entry |

## Development

```bash
pip install -e .
pip install pytest
python -m pytest tests/ -v
```

