"""Synchronous host orchestration around the compiled run_chunk kernel."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import TYPE_CHECKING

import jax

from evolucio.core.metrics import MetricsAccumulator
from evolucio.core.simulation import RunChunkResult, run_chunk
from evolucio.core.state import SimulationState

from .types import ChunkConsumer, HostChunkBatch, RunPlan, RunRuntimeResult

if TYPE_CHECKING:
    from evolucio.config.compile import CoreConfig

    from .stop_control import StopController


def run_simulation(
    *,
    state: SimulationState,
    accumulator: MetricsAccumulator,
    config: CoreConfig,
    plan: RunPlan,
    consumer: ChunkConsumer | None = None,
    stop_controller: StopController | None = None,
    on_dispatch: Callable[[int, int], None] | None = None,
    device_only: bool = False,
    observe_seconds: Callable[[str, float], None] | None = None,
    chunk_kernel: Callable[..., RunChunkResult] | None = None,
) -> RunRuntimeResult:
    """Execute exactly the horizon, streaming all metrics and events per chunk.

    Only the initial/final step scalars are read from the carry. State and
    accumulator are passed directly between compiled chunks. No extinction
    check or history retention changes the requested execution horizon.
    """
    if device_only and (consumer is not None or observe_seconds is None):
        raise ValueError("device-only execution requires a timing observer and no host consumer")
    initial_step = int(state.step)
    current_state = state
    current_accumulator = accumulator
    full_chunks, remainder = divmod(plan.total_steps, plan.chunk_steps)
    planned_chunks = full_chunks + int(remainder > 0)
    chunks_executed = 0
    start_step = initial_step

    for chunk_index in range(planned_chunks):
        if stop_controller is not None and stop_controller.stop_requested:
            break
        length = plan.chunk_steps if chunk_index < full_chunks else remainder
        end_step = start_step + length
        if on_dispatch is not None:
            on_dispatch(start_step, end_step)
        kernel_start = perf_counter() if observe_seconds is not None else 0.0
        execute_chunk = run_chunk if chunk_kernel is None else chunk_kernel
        chunk = execute_chunk(
            state=current_state,
            accumulator=current_accumulator,
            config=config,
            chunk_steps=length,
        )
        current_state = chunk.state
        current_accumulator = chunk.accumulator
        if observe_seconds is not None:
            jax.block_until_ready(chunk)  # pyright: ignore[reportUnknownMemberType]
            observe_seconds("kernel", perf_counter() - kernel_start)
        if not device_only:
            transfer_start = perf_counter() if observe_seconds is not None else 0.0
            host_metrics, host_events = jax.device_get((chunk.metrics, chunk.events))
            if observe_seconds is not None:
                observe_seconds("transfer", perf_counter() - transfer_start)
            if host_metrics.step.shape != (length,) or any(
                int(step) != start_step + offset for offset, step in enumerate(host_metrics.step)
            ):
                raise ValueError("metrics.step does not match the planned chunk interval")
            if consumer is not None:
                consumer(
                    HostChunkBatch(
                        chunk_index=chunk_index,
                        start_step=start_step,
                        end_step_exclusive=end_step,
                        metrics=host_metrics,
                        events=host_events,
                    )
                )
            del host_metrics, host_events
        start_step = end_step
        chunks_executed += 1
        # Release outputs before dispatching the next chunk, even without a sink.
        del chunk

    final_step = int(current_state.step)
    if final_step != start_step:
        raise ValueError("final state.step does not match the requested horizon")
    return RunRuntimeResult(
        state=current_state,
        accumulator=current_accumulator,
        initial_step=initial_step,
        final_step=final_step,
        steps_executed=final_step - initial_step,
        chunks_executed=chunks_executed,
    )
