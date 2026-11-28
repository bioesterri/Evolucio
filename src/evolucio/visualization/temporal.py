"""Headless plots of validated analytical tables."""

# Matplotlib artist stubs leave keyword arguments incompletely typed.
# pyright: reportUnknownMemberType=false

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from evolucio.analysis.energy import energy_and_resources, energy_by_window, energy_series
from evolucio.analysis.genetic_diversity import genetic_diversity_series
from evolucio.analysis.lineage_diversity import lineage_diversity_series
from evolucio.analysis.mortality import mortality_by_cause, mortality_by_window
from evolucio.analysis.population import demographic_flows_by_window, population_series
from evolucio.analysis.types import positive_int
from evolucio.analysis.windows import AnalysisRun, within

from .types import MAX_LINEAGES, WorldVisualizationConfig

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True)
class TemporalVisualizationConfig:
    window_steps: int = 100
    max_plot_points: int = 2000
    max_highlighted_lineages: int = 5
    figure_width: float = 10
    figure_height: float = 8
    dpi: int = 150
    show_environment_changes: bool = True

    def __post_init__(self) -> None:
        for name in ("window_steps", "max_plot_points", "max_highlighted_lineages"):
            positive_int(getattr(self, name), name)
        if not 4 <= self.max_plot_points <= 100_000:
            raise ValueError("max_plot_points must be between 4 and 100000")
        WorldVisualizationConfig(
            figure_width=self.figure_width,
            figure_height=self.figure_height,
            dpi=self.dpi,
        )
        if self.max_highlighted_lineages > MAX_LINEAGES:
            raise ValueError(f"at most {MAX_LINEAGES} highlighted lineages are supported")
        if type(self.show_environment_changes) is not bool:
            raise ValueError("show_environment_changes must be boolean")


DEFAULT_TEMPORAL_CONFIG = TemporalVisualizationConfig()
REDUCTION_METHOD = "ordered_bucket_min_max_with_null_breaks"


def envelope(values: np.ndarray, limit: int) -> np.ndarray:
    """Keep endpoints and chronological extrema of equal-count buckets."""
    size = len(values)
    if size <= limit:
        return np.arange(size)
    selected = {0, size - 1}
    for bucket in np.array_split(np.arange(1, size - 1), (limit - 2) // 2):
        observed = bucket[np.isfinite(values[bucket])]
        if len(observed):
            selected.add(int(observed[np.argmin(values[observed])]))
            selected.add(int(observed[np.argmax(values[observed])]))
        else:
            selected.add(int(bucket[0]))
    return np.asarray(sorted(selected))


def new_figure(config: TemporalVisualizationConfig) -> "Figure":
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(
        figsize=(config.figure_width, config.figure_height), dpi=config.dpi, layout="constrained"
    )
    FigureCanvasAgg(figure)
    return figure


@dataclass
class Plot:
    config: TemporalVisualizationConfig
    points: dict[str, int] = field(default_factory=dict[str, int])

    def series(
        self,
        axis: "Axes",
        frame: pl.DataFrame,
        x: str,
        y: str,
        label: str,
        *,
        sampled: bool = False,
        step: bool = False,
        color: str | None = None,
    ) -> None:
        horizontal = frame[x].to_numpy()
        values = frame[y].cast(pl.Float64).to_numpy()
        if not np.isfinite(values).any():
            axis.text(
                0.02,
                0.95 - 0.12 * len(axis.texts),
                f"{label}: No disponible",
                transform=axis.transAxes,
                va="top",
                fontsize=8,
            )
            self.points[label] = 0
            return
        selected = envelope(values, self.config.max_plot_points)
        coordinates = horizontal[selected]
        shown = values[selected].copy()
        self.points[label] = len(selected)
        if sampled:
            axis.plot(coordinates, shown, linestyle="none", marker=".", label=label, color=color)
            return
        # Insert a masked vertex if visual reduction removed a missing interval.
        gaps = np.flatnonzero(~np.isfinite(values))
        breaks = np.searchsorted(selected, gaps)
        breaks = np.unique(breaks[(breaks > 0) & (breaks < len(selected))])
        axis.plot(
            np.insert(coordinates, breaks, coordinates[breaks]),
            np.insert(shown, breaks, np.nan),
            label=label,
            color=color,
            drawstyle="steps-post" if step else "default",
            marker="." if len(selected) == 1 else None,
        )

    def bars(
        self,
        axis: "Axes",
        frame: pl.DataFrame,
        column: str,
        label: str,
        *,
        bottom: np.ndarray | None = None,
        color: str | None = None,
        selected: np.ndarray | None = None,
    ) -> None:
        if frame[column].null_count() == frame.height:
            unavailable(axis, f"{label}: no hi ha finestres amb un flux complet")
            self.points[label] = 0
            return
        values = frame[column].cast(pl.Float64).to_numpy()
        chosen = selected if selected is not None else envelope(values, self.config.max_plot_points)
        axis.bar(
            frame["covered_start"].to_numpy()[chosen],
            values[chosen],
            width=frame["steps_covered"].to_numpy()[chosen],
            align="edge",
            bottom=None if bottom is None else bottom[chosen],
            label=label,
            color=color,
            alpha=0.72,
        )
        self.points[label] = len(chosen)


def population_stock(data: AnalysisRun) -> pl.DataFrame:
    if not data.population_available:
        return (
            data.run.scan_metrics()
            .filter(within("step", data.coverage))
            .select(
                (pl.col("step") + 1).alias("state_step"), pl.col("alive_count").alias("population")
            )
            .collect()
        )
    series = (
        population_series(data).select("step", "population_before", "population_after").collect()
    )
    return pl.concat(
        [
            series.head(1).select(
                pl.col("step").alias("state_step"), pl.col("population_before").alias("population")
            ),
            series.select(
                (pl.col("step") + 1).alias("state_step"),
                pl.col("population_after").alias("population"),
            ),
        ]
    )


class MetricPlots:
    """Collect each analytical input once per requested collection of figures."""

    def __init__(self, data: AnalysisRun, config: TemporalVisualizationConfig) -> None:
        self.data = data
        self.config = config

    def draw(self, kind: str, axes: list["Axes"], plot: Plot) -> None:
        data, config = self.data, self.config
        sampled = data.metrics_interval > 1
        if kind == "population":
            axis = axes[0]
            stock = population_stock(data)
            plot.series(
                axis,
                stock,
                "state_step",
                "population",
                "Agents vius",
                sampled=not data.population_available and sampled,
                step=True,
            )
            axis.axhline(data.run.config.population.max_agents, linestyle=":", label="Capacitat")
            extinct = stock.filter(pl.col("population") == 0)
            if extinct.height:
                axis.axvline(
                    int(extinct["state_step"][0]), linestyle="--", label="Extinció observada"
                )
            axis.set(xlabel="state_step", ylabel="Agents")
        elif kind == "births-deaths":
            axis = axes[0]
            frame = demographic_flows_by_window(data, config.window_steps).collect()
            plot.bars(axis, frame, "births_total", "Naixements")
            plot.bars(axis, frame, "deaths_total", "Morts")
            axis.set(xlabel="Interval de steps executats", ylabel="Esdeveniments")
        elif kind in {"energy", "resources"}:
            self.energy(kind, axes, plot, sampled)
        elif kind == "mortality":
            by_cause = mortality_by_cause(data).collect()
            axes[0].bar(by_cause["cause_name"].to_list(), by_cause["death_count"].to_numpy())
            axes[0].tick_params(axis="x", labelrotation=20)
            frame = mortality_by_window(data, config.window_steps).collect()
            totals = frame.select("covered_start", "total_deaths").unique().sort("covered_start")
            bottom = np.zeros(totals.height)
            selected = envelope(totals["total_deaths"].to_numpy(), config.max_plot_points)
            for cause in by_cause["cause_name"].to_list():
                rows = frame.filter(pl.col("cause_name") == cause)
                plot.bars(
                    axes[1], rows, "death_count", str(cause), bottom=bottom, selected=selected
                )
                bottom += rows["death_count"].to_numpy()
            axes[0].set(ylabel="Morts per causa")
            axes[1].set(xlabel="Interval de steps executats", ylabel="Morts")
        elif kind == "diversity":
            genetic = (
                genetic_diversity_series(data)
                .collect()
                .with_columns(
                    (pl.col("step") + 1).alias("state_step"),
                    pl.when(pl.col("population") > 0)
                    .then("genetic_parameter_variance")
                    .alias("genetic_parameter_variance"),
                )
            )
            plot.series(
                axes[0],
                genetic,
                "state_step",
                "genetic_parameter_variance",
                "Variància dels paràmetres neuronals",
                sampled=sampled,
            )
            if data.population_available:
                lineage = lineage_diversity_series(data).collect()
                if lineage.height:
                    lineage = pl.concat(
                        [
                            lineage.with_columns((pl.col("step") + 1).alias("state_step")),
                            lineage.tail(1).with_columns(
                                pl.col("end_step_exclusive").alias("state_step")
                            ),
                        ]
                    )
                    for axis, column, label in (
                        (axes[1], "active_lineages", "Llinatges actius"),
                        (axes[1], "effective_lineages_shannon", "Llinatges efectius (Shannon)"),
                        (axes[2], "dominant_lineage_fraction", "Fracció del llinatge dominant"),
                    ):
                        plot.series(axis, lineage, "state_step", column, label, step=True)
                    axes[2].set_ylim(0, 1.05)
            else:
                for axis in axes[1:]:
                    unavailable(axis, "Genealogia validada necessària")
            axes[-1].set_xlabel("state_step")
        else:
            axis = axes[0]
            environment = (
                data.run.scan_metrics()
                .filter(within("step", data.coverage))
                .select((pl.col("step") + 1).alias("state_step"), "mean_environment")
                .collect()
            )
            plot.series(
                axis,
                environment,
                "state_step",
                "mean_environment",
                "Ambient mitjà observat",
                sampled=sampled,
            )
            if config.show_environment_changes:
                boundaries = {
                    boundary
                    for phase in data.run.config.world.environment_schedule
                    for boundary in (phase.start_step, phase.end_step)
                    if data.coverage.start_step <= boundary < data.coverage.end_step_exclusive
                }
                for index, boundary in enumerate(sorted(boundaries)):
                    axis.axvline(
                        boundary + 1,
                        linestyle=":",
                        color="grey",
                        label="Canvi programat (post-step)" if index == 0 else None,
                    )
            axis.set(xlabel="state_step", ylabel="Valor ambiental", ylim=(-0.03, 1.03))

    @cached_property
    def energy_inputs(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        population = self.data.run.scan_metrics().select(
            pl.col("step").cast(pl.Int64), "alive_count"
        )
        frame = (
            energy_series(self.data)
            .join(population, on="step", maintain_order="left")
            .with_columns(
                (pl.col("step") + 1).alias("state_step"),
                pl.when(pl.col("alive_count") > 0)
                .then("mean_energy_alive")
                .alias("mean_energy_alive"),
            )
            .collect()
        )
        return frame, energy_by_window(self.data, self.config.window_steps).collect()

    def energy(self, kind: str, axes: list["Axes"], plot: Plot, sampled: bool) -> None:
        frame, widths = self.energy_inputs
        if kind == "energy":
            plot.series(
                axes[0],
                frame,
                "state_step",
                "mean_energy_alive",
                "Energia mitjana (unitats per agent viu)",
                sampled=sampled,
            )
            plot.series(
                axes[1], frame, "state_step", "total_energy_alive", "Energia total", sampled=sampled
            )
            plot.bars(axes[2], widths, "gross_energy_cost_total", "Cost brut")
            plot.bars(axes[2], widths, "feeding_energy_gained_total", "Guany per alimentació")
            axes[0].set(xlabel="state_step", ylabel="Energia per agent viu")
            axes[1].set(xlabel="state_step", ylabel="Energia total")
        else:
            plot.series(
                axes[0], frame, "state_step", "total_resources", "Recursos totals", sampled=sampled
            )
            axes[0].set_xlabel("state_step")
            plot.bars(axes[1], widths, "resource_consumed_total", "Consum")
            _, resources = energy_and_resources(self.data, None, None)
            regeneration = resources.resource_regenerated_total
            value = (
                f"{regeneration.value:g} unitats"
                if regeneration.value is not None
                else "No disponible (balanç d'estocs o consum incomplet)"
            )
            axes[1].set_title(f"Regeneració efectiva del prefix\n{value}", fontsize=8)
        axes[-1].set_xlabel("Interval de steps executats")
        axes[-1].set_ylabel("Unitats del model")


PANEL_COUNTS = {
    "population": 1,
    "births-deaths": 1,
    "energy": 3,
    "resources": 2,
    "mortality": 2,
    "diversity": 3,
    "environment": 1,
}


def unavailable(axis: "Axes", reason: str) -> None:
    axis.text(0.03, 0.55, f"No disponible · {reason}", transform=axis.transAxes, fontsize=8)


def finish_axes(axes: list["Axes"]) -> None:
    for axis in axes:
        axis.grid(axis="y", alpha=0.18)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(loc="best", fontsize=8)


def render_metric_series(
    data: AnalysisRun,
    kind: str,
    *,
    config: TemporalVisualizationConfig = DEFAULT_TEMPORAL_CONFIG,
    plot: Plot | None = None,
) -> "Figure":
    figure = new_figure(config)
    axes = [figure.add_subplot(PANEL_COUNTS[kind], 1, i + 1) for i in range(PANEL_COUNTS[kind])]
    MetricPlots(data, config).draw(kind, axes, plot or Plot(config))
    finish_axes(axes)
    figure.suptitle(
        f"{kind} · {data.run.manifest.status.value} · "
        f"mètriques cada {data.metrics_interval} step(s)"
    )
    return figure
