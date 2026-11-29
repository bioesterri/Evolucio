"""Keep mandatory scenario IDs linked to tests actually selected by the CI marker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CATALOG = Path(__file__).with_name("scenarios.json")
ROOT = CATALOG.resolve().parents[2]


@pytest.mark.functional_e2e
def test_catalog_points_to_required_collected_tests() -> None:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    assert catalog["schema_version"] == 1
    rows = catalog["scenarios"]
    assert [row["scenario_id"] for row in rows] == [f"E{i:02d}" for i in range(1, 17)]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            "functional_e2e and not external_services",
        ],
        cwd=ROOT,
        env={key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"},
        timeout=90,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    nodes = set(result.stdout.splitlines())
    for row in rows:
        scenario = row["scenario_id"]
        assert row["validation_level"] in {"A", "B", "C"}, scenario
        assert row["functional_requirement"].strip(), scenario
        assert row["expected_outcome"].strip(), scenario
        references = row["test_reference"]
        assert isinstance(references, list) and references, scenario
        assert not (missing := set(references) - nodes), (scenario, missing)
