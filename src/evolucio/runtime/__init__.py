"""Host runtime API for exact, streamed simulation runs."""

from typing import TYPE_CHECKING

from .types import ChunkConsumer, HostChunkBatch, RunPlan, RunRuntimeResult

if TYPE_CHECKING:
    from .dto_conversion import (
        DTOChunkConsumer,
        birth_events_to_dtos,
        death_events_to_dtos,
        host_chunk_batch_to_dto,
        metrics_to_dtos,
    )
    from .modes import (
        BenchmarkResult,
        DebugFailure,
        DebugStepDiagnostic,
        InvariantDiagnostic,
        ModeRunResult,
        RunDiagnosticError,
        RunMode,
        RunModePolicy,
        SmokeReport,
        get_mode_policy,
        run_with_mode,
    )
    from .runner import run_simulation
    from .schema import (
        RUNTIME_SCHEMA_DIGEST,
        RUNTIME_SCHEMA_NAME,
        RUNTIME_SCHEMA_VERSION,
        runtime_schema_digest,
        runtime_schema_payload,
    )
    from .snapshot import simulation_state_to_snapshot


_EXPORT_MODULES = {
    **dict.fromkeys(
        (
            "BenchmarkResult",
            "DebugFailure",
            "DebugStepDiagnostic",
            "InvariantDiagnostic",
            "ModeRunResult",
            "RunDiagnosticError",
            "RunMode",
            "RunModePolicy",
            "SmokeReport",
            "get_mode_policy",
            "run_with_mode",
        ),
        ".modes",
    ),
    **dict.fromkeys(
        (
            "DTOChunkConsumer",
            "birth_events_to_dtos",
            "death_events_to_dtos",
            "host_chunk_batch_to_dto",
            "metrics_to_dtos",
        ),
        ".dto_conversion",
    ),
    **dict.fromkeys(
        (
            "RUNTIME_SCHEMA_DIGEST",
            "RUNTIME_SCHEMA_NAME",
            "RUNTIME_SCHEMA_VERSION",
            "runtime_schema_digest",
            "runtime_schema_payload",
        ),
        ".schema",
    ),
    "run_simulation": ".runner",
    "simulation_state_to_snapshot": ".snapshot",
}


def __getattr__(name: str) -> object:
    """Keep execution plans usable without initializing a device backend."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name == ".dto_conversion":
        from . import dto_conversion as module
    elif module_name == ".schema":
        from . import schema as module
    elif module_name == ".modes":
        from . import modes as module
    elif module_name == ".runner":
        from . import runner as module
    elif module_name == ".snapshot":
        from . import snapshot as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)


__all__ = [
    "RUNTIME_SCHEMA_DIGEST",
    "RUNTIME_SCHEMA_NAME",
    "RUNTIME_SCHEMA_VERSION",
    "BenchmarkResult",
    "ChunkConsumer",
    "DTOChunkConsumer",
    "DebugFailure",
    "DebugStepDiagnostic",
    "HostChunkBatch",
    "InvariantDiagnostic",
    "ModeRunResult",
    "RunDiagnosticError",
    "RunMode",
    "RunModePolicy",
    "RunPlan",
    "RunRuntimeResult",
    "SmokeReport",
    "birth_events_to_dtos",
    "death_events_to_dtos",
    "get_mode_policy",
    "host_chunk_batch_to_dto",
    "metrics_to_dtos",
    "run_simulation",
    "run_with_mode",
    "runtime_schema_digest",
    "runtime_schema_payload",
    "simulation_state_to_snapshot",
]
