"""The distributed configurations retain their declared scientific controls."""

import json
from pathlib import Path

import pytest

from evolucio.config import load_config
from evolucio.experiments.config_diff import compare_configs
from evolucio.experiments.design import load_design, resolve_design

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
REFERENCE = EXAMPLES / "reference"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("scarcity", {"world.initial_resource_mean", "world.resource_capacity"}),
        ("abundance", {"world.initial_resource_mean", "world.resource_capacity"}),
        ("no_mutation", {"evolution.bias_mutation_rate", "evolution.weight_mutation_rate"}),
        ("environmental_change", {"world.environment_schedule"}),
    ],
)
def test_reference_control_changes_only_declared_fields(case: str, expected: set[str]) -> None:
    baseline = load_config(REFERENCE / "configs" / "baseline.json")
    variant = load_config(REFERENCE / "configs" / f"{case}.json")
    assert {field.parameter_path for field in compare_configs(baseline, variant)} == expected


@pytest.mark.parametrize("number", [2, 3, 4])
def test_paired_designs_resolve_without_blocking_errors(number: int) -> None:
    design = load_design(REFERENCE / "experiments" / f"exp-{number:02}.json")
    resolved = resolve_design(design)
    assert not any(resolved.blocking_errors.values())
    assert set(design.seed_set) == {61, 73, 89}


def test_single_case_plan_and_standalone_configs() -> None:
    plan_path = REFERENCE / "experiments" / "exp-01.json"
    plan = json.loads(plan_path.read_text())
    assert plan["total_steps"] % plan["chunk_steps"] == 0
    assert set(plan["seed_set"]).isdisjoint({11, 23, 37})
    assert load_config(plan_path.parent / plan["config_path"]) == load_config(
        REFERENCE / "configs" / "baseline.json"
    )
    assert load_config(REFERENCE / "configs" / "smoke.json").runtime.steps == 4
    assert load_config(EXAMPLES / "benchmarks" / "01-small.json").runtime.steps == 7
