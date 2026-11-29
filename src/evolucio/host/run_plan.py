"""Validated host execution horizon and chunk size."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Execution horizon and technical batch size, separate from CoreConfig."""

    total_steps: int
    chunk_steps: int

    def __post_init__(self) -> None:
        for name in ("total_steps", "chunk_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be a Python int, not bool")
            if value <= 0:
                raise ValueError(f"{name} must be strictly positive")
