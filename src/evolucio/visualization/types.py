"""Host-only configuration for spatial diagnostic figures."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

MAX_FRAME_PIXELS = 4_000_000
MAX_LINEAGES = 8


class WorldMode(StrEnum):
    RESOURCES = "resources"
    OCCUPANCY = "occupancy"
    AGENT_ENERGY = "agent-energy"
    ENVIRONMENT = "environment"


@dataclass(frozen=True, slots=True)
class WorldVisualizationConfig:
    mode: WorldMode = WorldMode.RESOURCES
    figure_width: float = 8
    figure_height: float = 5
    dpi: int = 100
    show_agents: bool = True
    show_axes: bool = True
    show_colorbar: bool = True
    highlighted_lineage_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if type(self.mode) is not WorldMode:
            raise ValueError("invalid visualization mode")
        if any(
            type(size) not in (float, int) or not isfinite(size) or not 3 <= size <= 24
            for size in (self.figure_width, self.figure_height)
        ):
            raise ValueError("figure dimensions must be between 3 and 24 inches")
        if type(self.dpi) is not int or not 50 <= self.dpi <= 300:
            raise ValueError("dpi must be an integer between 50 and 300")
        if self.figure_width * self.figure_height * self.dpi**2 > MAX_FRAME_PIXELS:
            raise ValueError(f"figure exceeds {MAX_FRAME_PIXELS} pixels")
        if any(
            type(flag) is not bool
            for flag in (self.show_agents, self.show_axes, self.show_colorbar)
        ):
            raise ValueError("visibility options must be booleans")
        ids = self.highlighted_lineage_ids
        if (
            type(ids) is not tuple
            or len(ids) > MAX_LINEAGES
            or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"select at most {MAX_LINEAGES} distinct nonnegative lineage IDs")


@dataclass(frozen=True, slots=True)
class WorldMetadata:
    run_id: str
    resource_capacity: float
    death_threshold: float
    max_energy: float
    boundary_mode: str | None = None
    experiment_id: str | None = None
    case_id: str | None = None
    seed: int | None = None
    run_status: str | None = None
    root_run_id: str | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.resource_capacity) or self.resource_capacity < 0:
            raise ValueError("resource capacity must be finite and nonnegative")
        if (
            not isfinite(self.death_threshold)
            or not isfinite(self.max_energy)
            or not 0 <= self.death_threshold < self.max_energy
        ):
            raise ValueError("invalid energy bounds")
