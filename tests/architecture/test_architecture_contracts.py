"""Exercise the production contracts on synthetic packages."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/evolucio"
INFRASTRUCTURE = "Core and host DTOs cannot reach application infrastructure"
PERSISTENCE = "Persistence cannot reach consumers or the simulation runtime"


@pytest.mark.parametrize(
    ("imports", "broken"),
    [
        ({"core/__init__.py": "import evolucio.persistence"}, INFRASTRUCTURE),
        (
            {
                "core/__init__.py": "from . import helper",
                "core/helper.py": "from mlflow import MlflowClient as Client",
            },
            INFRASTRUCTURE,
        ),
        (
            {"analysis/__init__.py": "import evolucio.visualization"},
            "Analysis cannot reach visualization",
        ),
        (
            {
                "runtime/recorded_run.py": "import evolucio.persistence.local.artifacts",
                "persistence/local/artifacts.py": "import evolucio.runtime.recorded_run",
            },
            PERSISTENCE,
        ),
        (
            {
                "core/state.py": "from . import rng",
                "core/rng.py": "from evolucio import persistence as exported",
                "__init__.py": "from . import persistence",
            },
            INFRASTRUCTURE,
        ),
        (
            {
                "core/state.py": "from typing import TYPE_CHECKING\n"
                "def local():\n    if TYPE_CHECKING:\n        import mlflow as tracker\n",
            },
            INFRASTRUCTURE,
        ),
        ({"core/state.py": "from ..persistence import local"}, INFRASTRUCTURE),
        (
            {
                "config/compile.py": "from evolucio.core.config import CoreConfig",
                "core/config.py": "import equinox as eqx",
                "host/dto.py": "import numpy",
                "runtime/runner.py": "from evolucio.core.simulation import step",
                "runtime/recorded_run.py": "import evolucio.persistence.local.artifacts",
                "persistence/postgres/recording.py": "from evolucio.host import run_summary",
                "tracking/mlflow/live.py": "import evolucio.persistence.postgres",
                "analysis/population.py": "import evolucio.persistence.loaders.run_data",
                "visualization/summary.py": "import evolucio.analysis.population",
            },
            None,
        ),
    ],
    ids=[
        "core-persistence",
        "indirect-mlflow",
        "analysis-visualization",
        "cycle",
        "reexport",
        "local-type-checking",
        "relative",
        "permitted",
    ],
)
def test_production_contracts(tmp_path: Path, imports: dict[str, str], broken: str | None) -> None:
    package = tmp_path / "evolucio"
    for relative in {
        p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")
    } | imports.keys():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(imports.get(relative, ""), encoding="utf-8")

    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("lint-imports")),
            "--config",
            str(ROOT / "pyproject.toml"),
            "--no-cache",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr
    if broken is None:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0, output
        assert f"{broken} BROKEN" in output, output
