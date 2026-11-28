"""Place a snapshot on the same state-step axis as verified population stocks."""

# pyright: reportUnknownMemberType=false

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

from .temporal import Plot, TemporalVisualizationConfig, envelope, finish_axes

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from evolucio.host.dto import SimulationSnapshotDTO


@dataclass(frozen=True, slots=True)
class PopulationTimeline:
    stock: pl.DataFrame
    config: TemporalVisualizationConfig
    first_snapshot: int
    last_snapshot: int
    irregular: bool
    sampled: bool = False
    capacity: int | None = None
    display_stock: pl.DataFrame = field(init=False)

    def __post_init__(self) -> None:
        shown = envelope(self.stock["population"].to_numpy(), self.config.max_plot_points)
        object.__setattr__(self, "display_stock", self.stock[shown])

    def draw(self, figure: "Figure", snapshot: "SimulationSnapshotDTO") -> None:
        for axis in figure.axes:
            box = axis.get_position(original=True)
            axis.set_position((box.x0 * 0.55, box.y0, box.width * 0.55, box.height))
        for label in figure.texts:
            x, y = label.get_position()
            label.set_position((x * 0.55, y))
        axis = figure.add_axes((0.65, 0.23, 0.30, 0.55))
        plot = Plot(self.config)
        plot.series(
            axis,
            self.display_stock,
            "state_step",
            "population",
            "Trajectòria validada",
            sampled=self.sampled,
            step=True,
        )
        step = snapshot.state_step
        alive = snapshot.population.alive_count
        observed = self.stock["state_step"]
        index = observed.search_sorted(step)
        label = "Població del snapshot"
        if index < len(observed) and observed[index] == step:
            if int(self.stock["population"][index]) != alive:
                raise ValueError(
                    "snapshot and validated population disagree at the same state_step"
                )
            label = "Snapshot i trajectòria"
        axis.scatter([step], [alive], color="#d55e00", zorder=5, label=label)
        axis.axvline(step, color="#d55e00", linestyle=":")
        start = (
            min(self.first_snapshot, int(self.stock["state_step"][0]))
            if self.stock.height
            else self.first_snapshot
        )
        end = (
            max(self.last_snapshot, int(self.stock["state_step"][-1]))
            if self.stock.height
            else self.last_snapshot
        )
        axis.set(xlabel="state_step", ylabel="Agents vius", xlim=(start - 0.5, end + 0.5))
        if self.capacity is not None:
            axis.set_ylim(-0.5, self.capacity + 0.5)
        title = "Població i instant del snapshot"
        if self.irregular:
            title += "\nIntervals entre captures irregulars"
        axis.set_title(title, fontsize=9)
        finish_axes([axis])
