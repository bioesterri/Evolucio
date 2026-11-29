"""Explicit paired-seed experiments; importing plans never initializes JAX."""

from typing import TYPE_CHECKING

from .preflight import BatchPreflight, CasePreflight, expand_batch_plan, preflight_batch
from .seeds import SeedSet
from .types import (
    BATCH_INTERFACE_VERSION,
    BatchDefinitionError,
    BatchExecutionError,
    BatchPlan,
    BatchResult,
    BatchRunResult,
    BatchRunSpec,
    BatchRunStatus,
    ConsumerFactory,
    ExperimentCase,
)

if TYPE_CHECKING:
    from .batch import run_batch, seeds_for_case


def __getattr__(name: str) -> object:
    if name in {"run_batch", "seeds_for_case"}:
        from . import batch

        return getattr(batch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BATCH_INTERFACE_VERSION",
    "BatchDefinitionError",
    "BatchExecutionError",
    "BatchPlan",
    "BatchPreflight",
    "BatchResult",
    "BatchRunResult",
    "BatchRunSpec",
    "BatchRunStatus",
    "CasePreflight",
    "ConsumerFactory",
    "ExperimentCase",
    "SeedSet",
    "expand_batch_plan",
    "preflight_batch",
    "run_batch",
    "seeds_for_case",
]
