"""Versioned host contracts for persisted-run analysis."""

from dataclasses import dataclass
from enum import StrEnum

from evolucio.host.analysis_policy import DEFAULT_ANALYSIS_POLICY as DEFAULT_ANALYSIS_POLICY
from evolucio.host.analysis_policy import AnalysisPolicy as AnalysisPolicy
from evolucio.host.analysis_policy import positive_int as positive_int

ANALYSIS_SCHEMA_VERSION = 1
ANALYSIS_SCHEMAS = {
    "population_analysis": 1,
    "energy_analysis": 1,
    "mortality_analysis": 1,
    "survival_analysis": 1,
}


@dataclass(frozen=True, slots=True)
class AnalysisWindow:
    start_step: int
    end_step_exclusive: int

    def __post_init__(self) -> None:
        positive_int(self.end_step_exclusive, "end_step_exclusive")
        if type(self.start_step) is not int or not 0 <= self.start_step < self.end_step_exclusive:
            raise ValueError("expected 0 <= start_step < end_step_exclusive")


class Quality(StrEnum):
    EXACT = "EXACT"
    SAMPLED = "SAMPLED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class Coverage:
    start_step: int
    end_step_exclusive: int


@dataclass(frozen=True, slots=True)
class Metric:
    value: float | None
    source: str
    coverage: Coverage
    quality: Quality
    limitations: str | None = None


class AnalysisUnavailableError(ValueError):
    """Required scientific evidence is unavailable."""
