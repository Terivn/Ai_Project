"""Chạy test JS deterministic cho race UI (cần Node.js)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
SCRIPT = Path(__file__).with_name("test_ui_race.js")


@pytest.mark.skipif(NODE is None, reason="máy không có Node.js để chạy test UI")
def test_ui_latest_wins_runner():
    result = subprocess.run(
        [NODE, "--test", str(SCRIPT)],
        cwd=SCRIPT.parent.parent,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
