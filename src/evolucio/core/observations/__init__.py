"""Public local observation API."""

from typing import TYPE_CHECKING

from .schema import (
    OBSERVATION_SCHEMA_DIGEST,
    OBSERVATION_SCHEMA_NAME,
    OBSERVATION_SCHEMA_VERSION,
    OBSERVATION_SIZE,
    BlockedDirectionBit,
    ObservationFieldSpec,
    ObservationIndex,
    observation_schema_digest,
    observation_schema_payload,
)

if TYPE_CHECKING:
    from .build import build_observations


def __getattr__(name: str) -> object:
    if name == "build_observations":
        from .build import build_observations

        return build_observations
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "OBSERVATION_SCHEMA_DIGEST",
    "OBSERVATION_SCHEMA_NAME",
    "OBSERVATION_SCHEMA_VERSION",
    "OBSERVATION_SIZE",
    "BlockedDirectionBit",
    "ObservationFieldSpec",
    "ObservationIndex",
    "build_observations",
    "observation_schema_digest",
    "observation_schema_payload",
]
