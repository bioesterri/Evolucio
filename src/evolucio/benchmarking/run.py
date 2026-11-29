"""Repeatable host orchestration of the existing simulation and recording APIs."""

from __future__ import annotations

import cProfile
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import fmean, median, pstdev, quantiles
from time import perf_counter
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

import jax
import polars as pl

from evolucio.config.compile import (
    build_compile_signature,
    compile_config,
    compile_signature_digest,
)
from evolucio.config.freeze import freeze_config
from evolucio.core.metrics import create_empty_metrics_accumulator
from evolucio.core.simulation import run_chunk
from evolucio.persistence.local.artifacts import atomic_write_text
from evolucio.persistence.parquet.schemas import ParquetPersistencePolicy
from evolucio.persistence.zarr.schedule import next_chunk_length
from evolucio.persistence.zarr.schemas import ZarrCapturePolicy
from evolucio.runtime.benchmark import benchmark_chunk_lengths
from evolucio.runtime.dto_conversion import host_chunk_batch_to_dto
from evolucio.runtime.initialization import initialize_simulation
from evolucio.runtime.runner import run_simulation

from .memory import MemoryBudget, estimate_payload
from .observations import (
    BenchmarkDevice,
    HostMemory,
    artifact_sizes,
    device_memory,
    environment,
    jax_settings,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from evolucio.config import ExperimentConfig
    from evolucio.core.simulation import RunChunkResult
    from evolucio.host import ChunkTelemetryDTO
    from evolucio.runtime.types import HostChunkBatch, RunPlan

SCHEMA_VERSION = 1


class Mode(StrEnum):
    CORE = "core"
    RUNTIME = "runtime"
    RECORDED = "recorded"


@dataclass(frozen=True)
class Protocol:
    mode: Mode
    warmup_runs: int = 2
    repetitions: int = 5
    backend: Literal["cpu", "auto", "gpu"] = "cpu"
    disable_persistent_cache: bool = False
    profiler: Literal["python", "jax"] | None = None
    metrics_interval: int = 1
    snapshot_every: int | None = None
    checkpoint_every: int | None = None
    snapshot_final: bool = False
    checkpoint_final: bool = False

    def __post_init__(self) -> None:
        if self.warmup_runs < 1 or self.repetitions < 1:
            raise ValueError("warmup and repetition counts must be positive")
        if self.profiler is not None and self.repetitions != 1:
            raise ValueError("profiling requires exactly one measured repetition")
        if self.mode is not Mode.RECORDED and (
            self.capture_policy.enabled or self.metrics_interval != 1
        ):
            raise ValueError("capture and Parquet policies require recorded mode")
        ParquetPersistencePolicy(metrics_interval=self.metrics_interval)

    @property
    def capture_policy(self) -> ZarrCapturePolicy:
        return ZarrCapturePolicy(
            snapshot_interval=self.snapshot_every,
            checkpoint_interval=self.checkpoint_every,
            snapshot_on_completion=self.snapshot_final,
            checkpoint_on_completion=self.checkpoint_final,
            checkpoint_on_stop=False,
        )


def plan_metadata(config: ExperimentConfig, plan: RunPlan, protocol: Protocol) -> dict[str, object]:
    signature = build_compile_signature(config)
    return {
        "schema_version": SCHEMA_VERSION,
        "config": config.model_dump(mode="json"),
        "config_hash": freeze_config(config).config_hash,
        "compile_signature": asdict(signature),
        "compile_signature_hash": compile_signature_digest(signature),
        "plan": asdict(plan),
        "protocol": asdict(protocol),
        "adapters": (
            ["local", "parquet", "genome_store"]
            + (["zarr"] if protocol.capture_policy.enabled else [])
            if protocol.mode is Mode.RECORDED
            else []
        ),
    }


def preflight(
    config: ExperimentConfig,
    plan: RunPlan,
    protocol: Protocol,
    budget: MemoryBudget,
    *,
    host_rss: int | None = None,
) -> dict[str, object]:
    capture = protocol.capture_policy
    payload = estimate_payload(
        config,
        min(plan.total_steps, plan.chunk_steps),
        transfer=protocol.mode is not Mode.CORE,
        audit=protocol.mode is Mode.CORE,
        snapshot=capture.snapshot_interval is not None or capture.snapshot_on_completion,
        checkpoint=capture.checkpoint_interval is not None or capture.checkpoint_on_completion,
    )
    budget.check(payload, plan.chunk_steps, host_rss, cpu=protocol.backend == "cpu")
    return {
        "schema_version": SCHEMA_VERSION,
        "payload": asdict(payload),
        "limits": asdict(budget),
        "host_rss_at_check": host_rss,
        "not_estimated": [
            "XLA intermediates and allocator reservations",
            "Python objects, compiled executables and compression workspace",
            "total peak host and device allocation",
        ],
    }


def warmup_lengths(plan: RunPlan, protocol: Protocol) -> tuple[int, ...]:
    capture = protocol.capture_policy
    if not capture.enabled:
        return benchmark_chunk_lengths(plan)
    lengths: set[int] = set()
    offset = 0
    while offset < plan.total_steps:
        length = next_chunk_length(
            state_step=offset,
            remaining_steps=plan.total_steps - offset,
            chunk_steps=plan.chunk_steps,
            policy=capture,
        )
        lengths.add(length)
        offset += length
    return tuple(sorted(lengths))


def describe(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty benchmark")
    quartiles = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return {
        "min": min(values),
        "max": max(values),
        "mean": fmean(values),
        "median": median(values),
        "population_stddev": pstdev(values),
        "iqr": quartiles[2] - quartiles[0],
    }


def _write(path: Path, value: object) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


@contextmanager
def _profile(method: str | None, path: Path) -> Generator[None]:
    if method == "jax":
        with jax.profiler.trace(str(path)):  # pyright: ignore[reportUnknownMemberType]
            yield
    elif method == "python":
        with cProfile.Profile() as profile:
            yield
        profile.dump_stats(str(path / "host.pstats"))
    else:
        yield


def run(
    config: ExperimentConfig,
    plan: RunPlan,
    protocol: Protocol,
    budget: MemoryBudget,
    root: Path,
) -> Path:
    """Write an isolated bundle and synchronize every measured repetition."""
    rss = HostMemory()
    memory = preflight(config, plan, protocol, budget, host_rss=rss.process.memory_info().rss)
    metadata = plan_metadata(config, plan, protocol)
    if jax_settings()["jax_disable_jit"]:
        raise ValueError("benchmark requires JIT enabled")
    if protocol.disable_persistent_cache:
        jax.clear_caches()
        jax.config.update("jax_enable_compilation_cache", False)  # pyright: ignore[reportUnknownMemberType]
    devices = cast(
        list[BenchmarkDevice],
        jax.devices(None if protocol.backend == "auto" else protocol.backend),  # pyright: ignore[reportUnknownMemberType]
    )
    device = devices[0]
    path = root / uuid4().hex
    path.mkdir(parents=True)
    profiles = path / "profiles"
    profiles.mkdir()
    _write(path / "benchmark_plan.json", metadata)
    _write(path / "memory_budget.json", memory)
    _write(path / "environment.json", environment(device))
    _write(
        path / "manifest.json",
        {"schema_version": SCHEMA_VERSION, "status": "running", "benchmark_id": path.name},
    )
    start = perf_counter()
    try:
        with jax.default_device(device), rss:  # pyright: ignore[reportOptionalContextManager, reportArgumentType]
            phases, rows = _measure(
                config, plan, protocol, path, rss, budget, device.platform == "cpu"
            )
            rss.mark("after_execution")
            pl.DataFrame(rows).write_parquet(path / "measurements.parquet")
            observed_device = device_memory(device)
        summary: dict[str, object] = {
            **phases,
            "schema_version": SCHEMA_VERSION,
            "suite_wall_seconds": perf_counter() - start,
            "host_rss_bytes": rss.samples,
            "host_rss_sampling_seconds": rss.sample_interval_seconds,
            "device_memory": observed_device,
            "statistics": {
                field: describe([float(cast(int | float, row[field])) for row in rows])
                if rows[0][field] is not None
                else None
                for field in (
                    "execution_seconds",
                    "total_wall_seconds",
                    "steps_per_second",
                    "capacity_slot_steps_per_second",
                    "total_artifact_bytes",
                    "live_agent_steps_per_second",
                    "transfer_seconds",
                    "serialization_seconds",
                    "persistence_seconds",
                    "capture_boundary_seconds",
                    "finalization_seconds",
                )
            },
        }
        _write(path / "summary.json", summary)
    except (Exception, KeyboardInterrupt) as exc:
        _write(
            path / "manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "benchmark_id": path.name,
                "status": "failed",
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
        )
        raise
    _write(
        path / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "benchmark_id": path.name,
            "status": "completed",
        },
    )
    return path


def _measure(
    config: ExperimentConfig,
    plan: RunPlan,
    protocol: Protocol,
    path: Path,
    rss: HostMemory,
    budget: MemoryBudget,
    cpu: bool,
) -> tuple[dict[str, object], list[dict[str, str | int | float | None]]]:
    setup_start = perf_counter()
    prepared = compile_config(config)
    state = initialize_simulation(prepared.core, seed=config.seed)
    accumulator = create_empty_metrics_accumulator()
    jax.block_until_ready((state, accumulator))  # pyright: ignore[reportUnknownMemberType]
    initialization = perf_counter() - setup_start
    rss.mark("after_initialization")
    lengths = warmup_lengths(plan, protocol)
    compiled: dict[int, Callable[..., RunChunkResult]] = {}
    compile_times: dict[str, float] = {}
    executable_memory: dict[str, object] = {}
    if protocol.mode is Mode.CORE:
        for length in lengths:
            start = perf_counter()
            executable = run_chunk.lower(  # pyright: ignore[reportFunctionMemberAccess, reportUnknownMemberType]
                state=state,
                accumulator=accumulator,
                config=prepared.core,
                chunk_steps=length,
            ).compile()
            compile_times[str(length)] = perf_counter() - start
            compiled[length] = executable
            try:
                stats = executable.compiled.memory_analysis()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            except NotImplementedError:
                stats = None
            if stats is not None:
                budget.check_executable(
                    stats.argument_size_in_bytes
                    + stats.output_size_in_bytes
                    + stats.temp_size_in_bytes
                    - stats.alias_size_in_bytes,
                    cpu=cpu,
                    host_rss=rss.process.memory_info().rss,
                )
            executable_memory[str(length)] = (
                None
                if stats is None
                else {
                    "arguments": stats.argument_size_in_bytes,
                    "outputs": stats.output_size_in_bytes,
                    "temporary": stats.temp_size_in_bytes,
                    "aliases": stats.alias_size_in_bytes,
                }
            )

    def execute_chunk(**kwargs: object) -> RunChunkResult:
        length = kwargs["chunk_steps"]
        assert isinstance(length, int)
        return compiled[length](**kwargs)

    first: dict[str, float] = {}
    warmup = 0.0
    for attempt in range(protocol.warmup_runs):
        for length in lengths:
            start = perf_counter()
            kernel = execute_chunk if compiled else run_chunk
            output = kernel(
                state=state, accumulator=accumulator, config=prepared.core, chunk_steps=length
            )
            jax.block_until_ready(output)  # pyright: ignore[reportUnknownMemberType]
            elapsed = perf_counter() - start
            if attempt == 0:
                first[str(length)] = elapsed
            else:
                warmup += elapsed
            del output
    initial_population = int(state.population.alive.sum())
    core_mutation = 0
    if protocol.mode is Mode.CORE:
        # Obtain the exact event count from an untimed replay. Timed CORE
        # repetitions never transfer their output buffers.
        def audit_batch(batch: HostChunkBatch) -> None:
            nonlocal core_mutation
            core_mutation += int(batch.events.births.mutation_effective_count.sum())

        run_simulation(
            state=state,
            accumulator=accumulator,
            config=prepared.core,
            plan=plan,
            consumer=audit_batch,
            chunk_kernel=execute_chunk,
        )
    rows: list[dict[str, str | int | float | None]] = []
    for repetition in range(protocol.repetitions):
        timing: dict[str, float] = {}
        mutation = 0

        def observe(phase: str, seconds: float, totals: dict[str, float] = timing) -> None:
            totals[phase] = totals.get(phase, 0.0) + seconds

        def observe_telemetry(batch: ChunkTelemetryDTO) -> None:
            nonlocal mutation
            mutation += sum(event.mutation_effective_count for event in batch.events.births)

        def convert(batch: HostChunkBatch) -> None:
            start = perf_counter()
            telemetry = host_chunk_batch_to_dto(batch)
            observe("conversion", perf_counter() - start)
            observe_telemetry(telemetry)

        sizes: dict[str, int] = {}
        recorded_id = None
        with _profile(protocol.profiler, path / "profiles"):
            start = perf_counter()
            if protocol.mode is Mode.RECORDED:
                from evolucio.runtime.recorded_run import run_recorded_simulation

                recorded = run_recorded_simulation(
                    config=config,
                    compiled=prepared,
                    plan=plan,
                    output_root=path / "runs",
                    parquet_policy=ParquetPersistencePolicy(
                        metrics_interval=protocol.metrics_interval
                    ),
                    capture_policy=protocol.capture_policy,
                    observe_seconds=observe,
                    telemetry_consumer=observe_telemetry,
                )
                runtime = recorded.result.runtime
                recorded_id = recorded.manifest.run_id
            else:
                runtime = run_simulation(
                    state=state,
                    accumulator=accumulator,
                    config=prepared.core,
                    plan=plan,
                    device_only=protocol.mode is Mode.CORE,
                    observe_seconds=observe,
                    consumer=convert if protocol.mode is Mode.RUNTIME else None,
                    chunk_kernel=execute_chunk if compiled else None,
                )
            jax.block_until_ready((runtime.state, runtime.accumulator))  # pyright: ignore[reportUnknownMemberType]
            wall = perf_counter() - start
        if recorded_id is not None:
            sizes = artifact_sizes(path / "runs" / recorded_id)
        if runtime.steps_executed != plan.total_steps:
            raise RuntimeError("benchmark repetition did not complete its requested horizon")
        counts = runtime.accumulator
        final_population = int(runtime.state.population.alive.sum())
        live_steps = (
            None
            if bool(counts.count_overflow)
            else int(counts.alive_count_sum) + initial_population - final_population
        )
        births, deaths = int(counts.births_total), int(counts.deaths_total)
        total_bytes = sum(sizes.values())
        rows.append(
            {
                "repetition": repetition + 1,
                "steps_executed": plan.total_steps,
                "chunks_executed": runtime.chunks_executed,
                "initialization_seconds": timing.get("initialization"),
                "execution_seconds": timing.get("kernel", wall),
                "execution_scope": "synchronized_kernel",
                "transfer_seconds": timing.get("transfer"),
                "serialization_seconds": timing.get("conversion"),
                "persistence_seconds": timing.get("parquet_write"),
                "capture_boundary_seconds": timing.get("capture_boundary"),
                "finalization_seconds": timing.get("finalization"),
                "total_wall_seconds": wall,
                "steps_per_second": plan.total_steps / wall,
                "capacity_slot_steps_per_second": config.population.max_agents
                * plan.total_steps
                / wall,
                "live_agent_steps": live_steps,
                "live_agent_steps_per_second": None if live_steps is None else live_steps / wall,
                "births": births,
                "deaths": deaths,
                "mutation_effective_parameters": core_mutation
                if protocol.mode is Mode.CORE
                else mutation,
                "feeding_successes": int(counts.feeding_success_total),
                "resources_consumed": float(counts.resource_consumed_total),
                "total_artifact_bytes": total_bytes,
                "bytes_per_simulation_step": total_bytes / plan.total_steps,
                "bytes_per_birth_event": sizes["births"] / births
                if births and "births" in sizes
                else None,
                "bytes_per_death_event": sizes["deaths"] / deaths
                if deaths and "deaths" in sizes
                else None,
                "artifact_bytes_by_dataset": json.dumps(sizes, sort_keys=True),
                "recorded_run_id": recorded_id,
                "host_rss_after_repetition": rss.process.memory_info().rss,
            }
        )
    return {
        "initialization_seconds": initialization,
        "core_event_counts": "untimed_replay" if compiled else None,
        "compilation_seconds": sum(compile_times.values()) if compiled else None,
        "compilation_seconds_by_chunk": compile_times,
        "first_dispatch_seconds_by_chunk": first,
        "device_executable_memory_bytes_by_chunk": executable_memory,
        "warmup_seconds": warmup,
        "compilation_measurement": (
            "lower_and_compile_or_cache_lookup_then_first_execution"
            if compiled
            else "combined_compile_or_cache_lookup_and_first_execution"
        ),
    }, rows
