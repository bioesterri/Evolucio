"""Host result shared by recorded runs and registry observers."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RunSummary:
    steps_executed: int
    final_step: int
    alive_count: int
    births_total: int
    deaths_total: int
    active_lineage_count: int
    final_total_energy: float
    final_total_resources: float
