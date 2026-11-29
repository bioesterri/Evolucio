"""Verify benchmark layout, scientific neutrality and reporting on CPU."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import polars as pl
import pytest
from tests.regression.helpers import assert_pytree_equivalent
from typer.testing import CliRunner

from evolucio.benchmarking.compare import compare
from evolucio.benchmarking.memory import MemoryBudget, array_bytes, estimate_payload
from evolucio.benchmarking.observations import artifact_sizes, device_memory
from evolucio.benchmarking.run import Mode, Protocol, describe, run, warmup_lengths
from evolucio.cli.main import app
from evolucio.config import ExperimentConfig, load_config
from evolucio.config.compile import compile_config
from evolucio.core.metrics import create_empty_metrics_accumulator
from evolucio.core.simulation import run_chunk
from evolucio.persistence.loaders.run_data import open_run
from evolucio.persistence.zarr.checkpoint import load_checkpoint
from evolucio.runtime.initialization import initialize_simulation
from evolucio.runtime.runner import run_simulation
from evolucio.runtime.types import RunPlan

SMALL = Path("examples/benchmarks/01-small.json")


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    case = load_config(SMALL).model_dump()
    case["world"].update(width=4, height=4)
    case["population"].update(initial_agents=3, max_agents=8, max_births_per_step=2)
    return ExperimentConfig.model_validate(case)


def test_estimate_matches_real_arrays(config: ExperimentConfig) -> None:
    core = compile_config(config).core
    state = initialize_simulation(core, seed=config.seed)
    accum = create_empty_metrics_accumulator()
    chunk = run_chunk(state=state, accumulator=accum, config=core, chunk_steps=2)
    estimate = estimate_payload(config, 2, transfer=True, snapshot=True, checkpoint=True)
    assert estimate.world_state_bytes == array_bytes(state.world) == 192
    assert estimate.population_state_bytes == array_bytes(state.population)
    assert estimate.genome_batch_bytes == array_bytes(state.genomes)
    assert estimate.rng_and_counters_bytes == array_bytes((state.rng, state.ids))
    assert estimate.accumulator_bytes == array_bytes(accum)
    assert estimate.chunk_metrics_bytes == array_bytes(chunk.metrics)
    assert estimate.chunk_events_bytes == array_bytes(chunk.events)
    assert estimate.checkpoint_payload_bytes == array_bytes((state, accum))
    assert estimate.host_telemetry_bytes == array_bytes(
        jax.device_get((chunk.metrics, chunk.events))
    )
    larger = config.model_copy(
        update={"population": config.population.model_copy(update={"max_agents": 16})}
    )
    double = estimate_payload(larger, 4, transfer=True, snapshot=True, checkpoint=True)
    assert double.genome_batch_bytes == 2 * estimate.genome_batch_bytes
    assert double.chunk_metrics_bytes == 2 * estimate.chunk_metrics_bytes
    assert (
        double.largest_known_pairwise_mask_bytes == 4 * estimate.largest_known_pairwise_mask_bytes
    )
    length_only = estimate_payload(config, 4, transfer=False, snapshot=False, checkpoint=False)
    assert length_only.chunk_events_bytes == 2 * estimate.chunk_events_bytes
    assert (
        length_only.host_telemetry_bytes
        == length_only.snapshot_bytes
        == length_only.checkpoint_payload_bytes
        == 0
    )


@pytest.mark.parametrize(
    "limit",
    ["max_host_bytes", "max_device_bytes", "max_estimated_payload_bytes", "max_chunk_steps"],
)
def test_rejected_before_dispatch(
    config: ExperimentConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    dispatch = Mock(side_effect=AssertionError("benchmark initialized"))
    monkeypatch.setattr("evolucio.benchmarking.run.initialize_simulation", dispatch)
    with pytest.raises(ValueError, match="Memory budget exceeded"):
        run(config, RunPlan(3, 2), Protocol(Mode.RUNTIME), MemoryBudget(**{limit: 1}), tmp_path)
    dispatch.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "values", [{"max_host_bytes": 0}, {"safety_margin": 1}, {"safety_margin": float("nan")}]
)
def test_invalid_budget(values: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        MemoryBudget(**values)


def test_plan_dry_run_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatch = Mock(side_effect=AssertionError("benchmark dispatched"))
    monkeypatch.setattr("evolucio.benchmarking.run.compile_config", dispatch)
    cli = CliRunner()
    result = cli.invoke(app, ["benchmark", "estimate", str(SMALL), "--steps", "3"])
    assert result.exit_code == 0, result.exception
    assert json.loads(result.output)["memory"]["payload"]["genome_batch_bytes"] > 0
    blocked = cli.invoke(
        app,
        ["benchmark", "run", str(SMALL), "--max-device-bytes", "1", "--output-root", str(tmp_path)],
    )
    assert blocked.exit_code != 0
    assert not list(tmp_path.iterdir())
    dispatch.assert_not_called()


def test_serialized_bundle_and_equivalence(
    config: ExperimentConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed = []
    original = run_simulation
    sync = jax.block_until_ready
    synchronized = []

    def observe_sync(value: object) -> object:
        synchronized.append(type(value).__name__)
        return sync(value)

    def capture_runtime(**options: object) -> object:
        result = original(**options)
        observed.append((options["state"], options["accumulator"], result))
        return result

    monkeypatch.setattr(jax, "block_until_ready", observe_sync)
    monkeypatch.setattr("evolucio.benchmarking.run.run_simulation", capture_runtime)
    plan = RunPlan(3, 2)
    core_path = run(config, plan, Protocol(Mode.CORE, repetitions=2), MemoryBudget(), tmp_path)
    prof_path = run(
        config,
        plan,
        Protocol(Mode.RUNTIME, repetitions=1, profiler="python"),
        MemoryBudget(),
        tmp_path,
    )
    record_path = run(
        config,
        plan,
        Protocol(Mode.RECORDED, repetitions=1, snapshot_every=2, checkpoint_final=True),
        MemoryBudget(),
        tmp_path,
    )
    assert len(observed) == 4
    assert set(synchronized) >= {"RunChunkResult", "tuple"}
    for state, accumulator, outcome in observed:
        assert int(state.step) == int(accumulator.steps_accumulated) == 0
        assert_pytree_equivalent(outcome.state, observed[0][2].state)
        assert_pytree_equivalent(outcome.accumulator, observed[0][2].accumulator)
    assert (prof_path / "profiles/host.pstats").stat().st_size > 0
    assert warmup_lengths(plan, Protocol(Mode.RECORDED, snapshot_every=1)) == (1,)
    for path in (core_path, prof_path, record_path):
        summary = json.loads((path / "summary.json").read_text())
        assert json.loads((path / "manifest.json").read_text())["status"] == "completed"
        assert summary["schema_version"] == 1
        assert set(summary["first_dispatch_seconds_by_chunk"]) == {"1", "2"}
        assert summary["host_rss_bytes"]["peak"] > 0
        rows = pl.read_parquet(path / "measurements.parquet")
        assert (rows["steps_executed"] == 3).all()
        assert (rows["steps_per_second"].is_finite() & (rows["steps_per_second"] > 0)).all()
        assert (rows["execution_seconds"] <= rows["total_wall_seconds"]).all()
    assert pl.read_parquet(core_path / "measurements.parquet").height == 2
    record = pl.read_parquet(record_path / "measurements.parquet").row(0, named=True)
    recorded_dir = record_path / "runs" / record["recorded_run_id"]
    stored = open_run(recorded_dir)
    assert stored.manifest.final_step == 3
    assert sum(artifact_sizes(recorded_dir).values()) == record["total_artifact_bytes"]
    assert len(stored.list_checkpoints()) == len(stored.list_snapshots()) == 1
    restored = load_checkpoint(
        checkpoint_path=recorded_dir / stored.list_checkpoints()[0].relative_path
    )
    assert_pytree_equivalent(restored.state, observed[0][2].state)
    assert_pytree_equivalent(restored.accumulator, observed[0][2].accumulator)
    assert record["transfer_seconds"] is not None
    assert record["persistence_seconds"] > 0 and record["finalization_seconds"] > 0
    for path in (prof_path, record_path):
        with pytest.raises(ValueError, match="Incompatible workload"):
            compare(core_path, path, 10)
    assert not compare(core_path, core_path, 10)["regression"]


def test_unavailable_memory_and_statistics() -> None:
    assert device_memory(SimpleNamespace(memory_stats=lambda: None))["bytes_in_use"] == {
        "value": None,
        "availability": "unavailable",
    }
    assert describe([1, 2, 3, 4]) == pytest.approx(
        {
            "min": 1,
            "max": 4,
            "median": 2.5,
            "mean": 2.5,
            "population_stddev": 1.11803398875,
            "iqr": 1.5,
        }
    )
    with pytest.raises(ValueError):
        describe([])
    with pytest.raises(ValueError):
        Protocol(Mode.RUNTIME, warmup_runs=0)
    with pytest.raises(ValueError):
        Protocol(Mode.CORE, checkpoint_final=True)


def test_comparison_regression_and_environment(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("baseline", "candidate")]
    for path, throughput in zip(paths, (100, 80), strict=True):
        path.mkdir()
        documents = {
            "manifest": {"schema_version": 1, "status": "completed"},
            "environment": {"backend": "cpu", "git_commit": path.name},
            "benchmark_plan": {"protocol": asdict(Protocol(Mode.CORE))},
            "summary": {
                "schema_version": 1,
                "host_rss_bytes": {"peak": 100},
                "device_memory": {"peak_bytes_in_use": {"value": None}},
                "statistics": {
                    metric: {"median": throughput if metric == "steps_per_second" else 0}
                    for metric in (
                        "steps_per_second",
                        "total_wall_seconds",
                        "execution_seconds",
                        "total_artifact_bytes",
                    )
                },
            },
        }
        for name, doc in documents.items():
            (path / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    result = compare(*paths, 10)
    assert result["regression"] is True
    assert result["changes"]["steps_per_second"]["percent_change"] == -20
    assert result["changes"]["total_artifact_bytes"]["percent_change"] is None
    cli = CliRunner().invoke(app, ["benchmark", "compare", *map(str, paths)])
    assert cli.exit_code == 1
    (paths[1] / "environment.json").write_text('{"backend":"gpu"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible environments"):
        compare(*paths, 10)


def test_cli_run_profile_and_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = CliRunner()
    execute = Mock(return_value=tmp_path / "example")
    dispatch = Mock()
    monkeypatch.setattr("evolucio.benchmarking.run.run", execute)
    monkeypatch.setattr("evolucio.cli.benchmark_commands.subprocess.run", dispatch)
    for args in (
        ["run", "--mode", "runtime"],
        ["profile", "--mode", "recorded", "--instrument", "jax", "--checkpoint-final"],
    ):
        command, *options = args
        result = cli.invoke(app, ["benchmark", command, str(SMALL), *options])
        assert result.exit_code == 0, result.exception
        assert result.output.strip() == str(tmp_path / "example")
    assert execute.call_args_list[0].args[2].mode is Mode.RUNTIME
    assert execute.call_args_list[1].args[2].profiler == "jax"
    assert execute.call_args_list[1].args[2].capture_policy.checkpoint_on_completion

    result = cli.invoke(app, ["benchmark", "suite", "--disable-persistent-cache"])
    assert result.exit_code == 0, result.exception
    assert "05-scalability BLOCKED" in result.output
    assert dispatch.call_count == 5
    assert all("--disable-persistent-cache" in call.args[0] for call in dispatch.call_args_list)
    blocked = cli.invoke(app, ["benchmark", "suite", "--max-device-bytes", "1"])
    assert blocked.exit_code == 2
    missing = cli.invoke(app, ["benchmark", "suite", "--scenarios", str(tmp_path)])
    assert isinstance(missing.exception, ValueError)


def test_failed_bundle_keeps_diagnostics(
    config: ExperimentConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "evolucio.benchmarking.run._measure", Mock(side_effect=OSError("synthetic failure"))
    )
    with pytest.raises(OSError, match="synthetic failure"):
        run(config, RunPlan(3, 2), Protocol(Mode.CORE), MemoryBudget(), tmp_path)
    (path,) = tmp_path.iterdir()
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error_type"] == "OSError"
    with pytest.raises(ValueError, match="incomplete benchmark"):
        compare(path, path, 10)


def test_compiler_memory_budget_checks_before_core_output() -> None:
    budget = MemoryBudget(max_device_bytes=1000, max_host_bytes=2000, safety_margin=0.1)
    budget.check_executable(900, cpu=True, host_rss=900)
    with pytest.raises(ValueError, match="compiled device bytes"):
        budget.check_executable(901, cpu=False, host_rss=0)
    with pytest.raises(ValueError, match="compiled host bytes"):
        budget.check_executable(900, cpu=True, host_rss=901)
