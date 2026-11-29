"""Check imports and computation in clean interpreters."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).with_name("isolated_imports.py").resolve()


@pytest.mark.parametrize(
    "mode",
    [
        "root",
        "host",
        "config",
        "core",
        "smoke",
        "entrypoints",
        "visualization",
        "snapshot",
        "tracking",
    ],
)
def test_isolated_process(mode: str, tmp_path: Path) -> None:
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_DISABLE_JIT": "0"}
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(CHECK), mode],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
