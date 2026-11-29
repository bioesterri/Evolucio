"""Timing of the normal host runtime after discarded, synchronized warmup."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from time import perf_counter
from typing import TYPE_CHECKING

import jax

from evolucio.core.simulation import run_chunk

from .modes import BenchmarkResult, ModeRunResult, RunMode
from .runner import run_simulation
from .types import ChunkConsumer, HostChunkBatch, RunPlan

if TYPE_CHECKING:
    from evolucio.config.compile import CoreConfig
    from evolucio.core.metrics import MetricsAccumulator
    from evolucio.core.state import SimulationState

    from .stop_control import StopController


def benchmark_chunk_lengths(plan: RunPlan) -> tuple[int, ...]:
    full_chunks, remainder = divmod(plan.total_steps, plan.chunk_steps)
    return ((plan.chunk_steps,) if full_chunks else ()) + ((remainder,) if remainder else ())


def run_benchmark(
    *,
    state: SimulationState,
    accumulator: MetricsAccumulator,
    config: CoreConfig,
    plan: RunPlan,
    telemetry_consumer: ChunkConsumer | None = None,
    stop_controller: StopController | None = None,
    on_dispatch: Callable[[int, int], None] | None = None,
) -> ModeRunResult:
    """Measure host + kernel + required host boundary, without DTO consumers."""
    for length in benchmark_chunk_lengths(plan):
        if stop_controller is not None and stop_controller.stop_requested:
            break
        warmup = run_chunk(state=state, accumulator=accumulator, config=config, chunk_steps=length)
        jax.block_until_ready(warmup)  # pyright: ignore[reportUnknownMemberType]
        del warmup
    jax.block_until_ready((state, accumulator))  # pyright: ignore[reportUnknownMemberType]
    device = next(iter(state.step.devices()))
    recording_seconds = 0.0

    def record(batch: HostChunkBatch) -> None:
        nonlocal recording_seconds
        if telemetry_consumer is not None:
            recording_start = perf_counter()
            telemetry_consumer(batch)
            recording_seconds += perf_counter() - recording_start

    start = perf_counter()
    runtime = run_simulation(
        state=state,
        accumulator=accumulator,
        config=config,
        plan=plan,
        consumer=record if telemetry_consumer is not None else None,
        stop_controller=stop_controller,
        on_dispatch=on_dispatch,
    )
    jax.block_until_ready((runtime.state, runtime.accumulator))  # pyright: ignore[reportUnknownMemberType]
    if (
        stop_controller is not None
        and stop_controller.stop_requested
        and runtime.steps_executed != plan.total_steps
    ):
        return ModeRunResult(RunMode.BENCHMARK, runtime)
    elapsed = perf_counter() - start - recording_seconds
    if not isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("benchmark elapsed_seconds must be finite and strictly positive")
    return ModeRunResult(
        RunMode.BENCHMARK,
        runtime,
        benchmark=BenchmarkResult(
            total_steps=plan.total_steps,
            chunks_executed=runtime.chunks_executed,
            elapsed_seconds=elapsed,
            steps_per_second=plan.total_steps / elapsed,
            initial_step=runtime.initial_step,
            final_step=runtime.final_step,
            platform=device.platform,
            device_kind=device.device_kind,
        ),
    )
