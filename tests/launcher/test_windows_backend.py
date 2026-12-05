"""Offline checks for the Bash entry point used by the Windows menu."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "windows" / "launcher.sh"


def launch(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env={**os.environ, "HOME": str(home)},
        text=True,
        capture_output=True,
        check=False,
    )


def executable(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\nset -eu\n" + script)
    path.chmod(0o755)


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    home = tmp_path / "Usuari amb accents à"
    engine = home / ".local/share/evolucio/motor-v0.1.0"
    (engine / ".git").mkdir(parents=True)
    executable(
        home / ".local/bin/git",
        'case "$3" in rev-parse) echo 7fe32fef460f9d2cde930e2976d65057d273acb2 ;; '
        'status) test ! -f "$HOME/modificat" || echo " M baseline.json" ;; *) exit 2 ;; esac',
    )
    executable(engine / ".venv/bin/python", "exit 0")
    executable(
        engine / ".venv/bin/evolucio",
        """
case "$1 $2" in
    "run examples/reference/configs/baseline.json") mkdir -p "${!#}/run-id" ;;
    "artifacts verify") test -d "$3" ;;
    "data validate") test ! -f "$HOME/invalid" ;;
    "visualize animate") echo GIF > "${!#}" ;;
    *) exit 2 ;;
esac
""",
    )
    return home


def test_missing_engine(tmp_path: Path) -> None:
    result = launch(tmp_path, "run", "exemple")
    assert result.returncode != 0
    assert "Falta el motor" in result.stderr


def test_changed_engine(prepared: Path) -> None:
    (prepared / "modificat").touch()
    result = launch(prepared, "run", "exemple")
    assert result.returncode != 0
    assert "diferent de la publicada" in result.stderr


def test_missing_dependencies(prepared: Path) -> None:
    (prepared / ".local/share/evolucio/motor-v0.1.0/.venv/bin/python").unlink()
    result = launch(prepared, "run", "exemple")
    assert result.returncode != 0
    assert "Tria «Preparar»" in result.stderr


def test_preserves_previous_and_partial_results(prepared: Path) -> None:
    results = prepared / "Evolucio/Resultats"
    assert launch(prepared, "run", "primera").returncode == 0
    gif = results / "primera/baseline.gif"
    gif.write_bytes(b"previous")
    assert launch(prepared, "run", "primera").returncode != 0
    (prepared / "invalid").touch()
    failed = launch(prepared, "run", "segona")
    assert failed.returncode != 0
    assert "verificació" in failed.stderr
    assert gif.read_bytes() == b"previous"
    assert (results / "segona/dades/run-id").is_dir()
    assert not (results / "segona/baseline.gif").exists()
