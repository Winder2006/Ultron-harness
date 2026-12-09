# Ultron

A terminal AI agent that can search the web, read pages, drive a headless browser, work with files and run
commands, built to run inside a locked-down Linux box. It talks to any OpenAI-compatible API (including
uncensored models), plans its work with a visible checklist, and has a "loop guard" that makes it change approach
when it gets stuck.

What keeps it in check:

- **File tools** only touch one folder, `workspace/` (no `..`, absolute paths, symlinks or hard links).
- **Shell commands** run in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox with **no network**
  and only the workspace visible. Anything that needs more asks you `y/N` first.
- **Web requests** (fetches and every browser request) are blocked from reaching private or local addresses.
- **Web content** is labelled as untrusted data, so pages can't pass themselves off as instructions.
- **`/undo`** reverts the workspace to before the last change.

> **Run it somewhere disposable.** The model writes and runs code. Use a separate machine, a VM, or a dedicated
> WSL distro (see [Windows](#windows-recommended-a-dedicated-wsl-distro)) with a user that has no `sudo`.
> Your prompts, and every file and page the agent reads, go to your model provider.

---

## Requirements

- Linux x86_64 with **Python 3.12** (tested on Ubuntu 24.04, including under WSL2)
- An API key for an **OpenAI-compatible endpoint** (must be `https://`)
- Optional: a [Brave Search API](https://brave.com/search/api/) key for the `web_search` tool

## Setup (Ubuntu / WSL, about 5 minutes)

**1. System packages** (the only step that needs `sudo`, apart from the browser libraries in step 4):

```bash
sudo apt update && sudo apt install -y git python3-venv bubblewrap
```

**2. Get the code.** Clone it into a `harness` folder inside a folder of its own. Ultron keeps its workspace,
logs and saved sessions next to the `harness` folder:

```bash
mkdir -p ~/agent-sandbox && cd ~/agent-sandbox
git clone https://github.com/Winder2006/Ultron-harness.git harness
cd harness
```

**3. Python packages** (exact versions, checked against their hashes):

```bash
python3 -m venv .venv
.venv/bin/pip install --require-hashes --only-binary=:all: --no-deps -r requirements.txt
```

**4. The headless browser** (Chromium, via Playwright):

```bash
sudo .venv/bin/playwright install-deps chromium      # system libraries Chromium needs
.venv/bin/playwright install --only-shell chromium   # the browser itself, into ~/.cache
```

**5. Your settings:**

```bash
cp .env.example .env && chmod 600 .env
nano .env        # Ctrl+O, Enter to save; Ctrl+X to quit
```

Fill in the first three (everything else in the file is optional):

| Setting | What to put |
|---|---|
| `LLM_BASE_URL` | Your provider's API URL, e.g. `https://api.refuseless.com/v1` or `https://api.fireworks.ai/inference/v1` |
| `LLM_API_KEY` | Your API key |
| `MODEL` | The model ID to use |
| `BRAVE_API_KEY` | Optional. Leave it empty to turn `web_search` off |

**6. Run it:**

```bash
.venv/bin/python ultron.py
```

The status line at the top shows the model, which tools are on, and what will ask for approval. Type a request
and press Enter. `/help` lists the commands; `/exit` (or Ctrl+D) quits.

### Optional: an `ultron` command

So you can start it from any folder:

```bash
mkdir -p ~/.local/bin
cat > ~/.local/bin/ultron <<'EOF'
#!/bin/sh
exec "$HOME/agent-sandbox/harness/.venv/bin/python" "$HOME/agent-sandbox/harness/ultron.py" "$@"
EOF
chmod +x ~/.local/bin/ultron
```

Open a new terminal (Ubuntu adds `~/.local/bin` to your `PATH` at login), then just type `ultron`.

### Optional: run the tests

```bash
.venv/bin/pip install --require-hashes --only-binary=:all: --no-deps -r requirements-dev.txt
.venv/bin/python -m pytest -m "not browser"   # quick set, a few seconds
.venv/bin/python -m pytest                    # everything, including the browser tests (slow)
```

The tests never call a real model, so they cost nothing.

---

## Using it

| | |
|---|---|
| Ctrl+C | Cancels the current turn |
| `/details` | Shows the tool calls and results behind the last answer |
| `/undo` | Reverts the last change to the workspace (repeat to go further back) |
| `/model <id>` | Switches model for this session (`/model` alone lists them) |
| `/history`, `/resume` | Lists earlier sessions and picks one up again (every session is saved) |
| `/auto on` | Stops the approval prompts for ordinary work (risky commands are still blocked or asked about) |
| `/help` | Everything else |

Handy flags: `ultron -p "task"` runs one task and prints only the answer, `--resume` continues the last session,
`--no-browser` / `--no-shell` turn those tools off, and `--verbose` shows every tool call as it happens.

Your files go in `~/agent-sandbox/workspace`. That folder is the only one the agent's file tools and sandboxed
commands can see.

## Windows: recommended, a dedicated WSL distro

This keeps the agent away from your Windows files and your main Linux setup. In PowerShell:

```powershell
wsl --install -d Ubuntu-24.04 --name agent-sandbox
```

Create a user when asked, follow the [setup](#setup-ubuntu--wsl-about-5-minutes) inside it, then lock it down.
As root (`wsl -d agent-sandbox -u root`), write this to `/etc/wsl.conf`:

```ini
[automount]
enabled=false
mountFsTab=false

[interop]
enabled=false
appendWindowsPath=false
```

Then, from PowerShell, run `wsl --terminate agent-sandbox`. Windows drives are no longer mounted inside the
distro, and it can't launch Windows programs. For more isolation, take your user out of the `sudo` group
(`deluser <you> sudo`, as root) and do any admin through `wsl -d agent-sandbox -u root`.

Start Ultron from PowerShell with `wsl -d agent-sandbox --cd ~ -- ~/.local/bin/ultron`.

## Troubleshooting

| You see | What to do |
|---|---|
| `shell sandbox unavailable (...); every shell command will ask` | bubblewrap is missing, or the system blocks unprivileged user namespaces (common on Ubuntu 24.04 desktop, rare in WSL). Ultron still works, but asks before every command. Install `bubblewrap`, or accept the prompts |
| `pip` says a hash doesn't match, or no matching wheel | The lock file is for Linux x86_64 + Python 3.12. On anything else use `.venv/bin/pip install -r requirements.in` (latest versions, unpinned) |
| `LLM_BASE_URL must use https://` | Use your provider's `https://` URL. Plain `http://` is refused so your key is never sent unencrypted |
| Browser tools fail to start | Re-run step 4, or start with `--no-browser` |
| `web_search` is missing from the tool list | Set `BRAVE_API_KEY` in `.env` |

## What's here

| Path | |
|---|---|
| `ultron.py` | Launcher |
| `agent_harness/` | The agent: `loop.py` (the agent loop), `ui.py` (terminal display), `tools/` (files, shell, web, browser, ...), `netguard.py` and `egress.py` (network checks), `danger.py` (auto-mode blocklist) |
| `tests/` | The test suite (no real API calls) |
| `.env.example` | Every setting, with comments |
| `requirements.in` / `requirements.txt` | Direct dependencies / the hash-pinned lock |

Keep `.env` to yourself. It's in `.gitignore`, and it holds your API keys.
