"""Operational run mode shared by the runtime and run metadata."""

from enum import StrEnum


class RunMode(StrEnum):
    """Operational instrumentation, never scientific model configuration."""

    SMOKE = "smoke"
    DEBUG = "debug"
    EXPERIMENT = "experiment"
    BENCHMARK = "benchmark"
