"""Stable public vocabulary for the functional simulation core."""

from .codes import (
    ACTION_COUNT,
    DEATH_CAUSE_COUNT,
    RNG_STREAM_COUNT,
    ActionCode,
    DeathCauseCode,
    RngStreamCode,
)
from .dtypes import (
    CODE_DTYPE,
    COUNT_DTYPE,
    ID_DTYPE,
    INDEX_DTYPE,
    MASK_DTYPE,
    REAL_DTYPE,
    STEP_DTYPE,
)
from .types import AgentId, Array, GenomeId, LineageId, Shape, StepIndex

_ID_EXPORTS = frozenset(
    [
        "FIRST_ID",
        "MAX_NEXT_ID",
        "NULL_ID",
        "allocate_agent_ids",
        "allocate_genome_ids",
        "allocate_ids",
        "create_id_counters",
    ]
)
_STATE_EXPORTS = frozenset(["IdCounters", "PopulationState", "SimulationState", "WorldState"])
_RNG_EXPORTS = frozenset(
    [
        "PRNG_IMPLEMENTATION",
        "RngState",
        "advance_rng",
        "create_rng_state",
        "derive_entity_keys",
        "derive_indexed_key",
        "derive_stream_key",
    ]
)

__all__ = [
    "ACTION_COUNT",
    "CODE_DTYPE",
    "COUNT_DTYPE",
    "DEATH_CAUSE_COUNT",
    "ID_DTYPE",
    "INDEX_DTYPE",
    "MASK_DTYPE",
    "REAL_DTYPE",
    "RNG_STREAM_COUNT",
    "STEP_DTYPE",
    "ActionCode",
    "AgentId",
    "Array",
    "DeathCauseCode",
    "GenomeId",
    "LineageId",
    "RngStreamCode",
    "Shape",
    "StepIndex",
]


def __getattr__(name: str) -> object:
    """Resolve later core symbols lazily when their modules are present."""
    if name in _ID_EXPORTS or name.startswith("allocate_"):
        from . import ids as module
    elif name in _RNG_EXPORTS or name.startswith("derive_"):
        from . import rng as module
    elif name in _STATE_EXPORTS:
        from . import state as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
