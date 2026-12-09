"""Launcher for the `ultron` command: runs the harness from its own folder, whatever the current directory."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_harness.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
