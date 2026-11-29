"""Public simulation-step and compiled-chunk API."""

from typing import TYPE_CHECKING

from .schema import (
    RUN_CHUNK_EARLY_STOP,
    RUN_CHUNK_OUTPUT_POLICY,
    RUN_CHUNK_SCAN_KIND,
    RUN_CHUNK_SCHEMA_DIGEST,
    RUN_CHUNK_SCHEMA_NAME,
    RUN_CHUNK_SCHEMA_VERSION,
    RUN_CHUNK_UNROLL,
    SIMULATION_STEP_PHASES,
    SIMULATION_STEP_SCHEMA_DIGEST,
    SIMULATION_STEP_SCHEMA_NAME,
    SIMULATION_STEP_SCHEMA_VERSION,
    run_chunk_schema_digest,
    run_chunk_schema_payload,
    simulation_step_schema_digest,
    simulation_step_schema_payload,
)

if TYPE_CHECKING:
    from .chunk import RunChunkResult, run_chunk, run_chunk_impl
    from .step import (
        CheckedSimulationStepResult,
        SimulationStepResult,
        simulation_step,
        simulation_step_checked,
    )


def __getattr__(name: str) -> object:
    if name in {"RunChunkResult", "run_chunk", "run_chunk_impl"}:
        from . import chunk as module
    elif name in {
        "CheckedSimulationStepResult",
        "SimulationStepResult",
        "simulation_step",
        "simulation_step_checked",
    }:
        from . import step as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)


__all__ = [
    "RUN_CHUNK_EARLY_STOP",
    "RUN_CHUNK_OUTPUT_POLICY",
    "RUN_CHUNK_SCAN_KIND",
    "RUN_CHUNK_SCHEMA_DIGEST",
    "RUN_CHUNK_SCHEMA_NAME",
    "RUN_CHUNK_SCHEMA_VERSION",
    "RUN_CHUNK_UNROLL",
    "SIMULATION_STEP_PHASES",
    "SIMULATION_STEP_SCHEMA_DIGEST",
    "SIMULATION_STEP_SCHEMA_NAME",
    "SIMULATION_STEP_SCHEMA_VERSION",
    "CheckedSimulationStepResult",
    "RunChunkResult",
    "SimulationStepResult",
    "run_chunk",
    "run_chunk_impl",
    "run_chunk_schema_digest",
    "run_chunk_schema_payload",
    "simulation_step",
    "simulation_step_checked",
    "simulation_step_schema_digest",
    "simulation_step_schema_payload",
]
