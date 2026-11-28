"""Select and render lineage trajectories from the committed prefix."""

# pyright: reportUnknownMemberType=false

from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from evolucio.analysis.genealogy import genealogy_nodes
from evolucio.analysis.lineage_dynamics import lineage_extinction_summary, lineage_population_series
from evolucio.analysis.windows import AnalysisRun

from .temporal import (
    DEFAULT_TEMPORAL_CONFIG,
    Plot,
    TemporalVisualizationConfig,
    envelope,
    finish_axes,
    new_figure,
    population_stock,
    unavailable,
)
from .world import LINEAGE_COLORS

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class LineageRank(StrEnum):
    DESCENDANTS = "descendants"
    FINAL_POPULATION = "final-population"
    DURATION = "duration"


def select_lineages(
    summary: pl.DataFrame,
    limit: int,
    explicit: tuple[int, ...],
    rank: LineageRank,
) -> tuple[int, ...]:
    if explicit:
        if len(explicit) > limit or len(set(explicit)) != len(explicit):
            raise ValueError("too many or duplicate highlighted lineages")
        if set(explicit).difference(summary["lineage_id"].to_list()):
            raise ValueError("explicit lineage ids must exist in the observed genealogy")
        return explicit
    column = {
        LineageRank.DESCENDANTS: "total_descendants",
        LineageRank.FINAL_POPULATION: "alive_final",
        LineageRank.DURATION: "duration_observed_steps",
    }[rank]
    return tuple(
        summary.sort([column, "lineage_id"], descending=[True, False])
        .head(limit)["lineage_id"]
        .to_list()
    )


def lineage_table(data: AnalysisRun) -> pl.DataFrame:
    return (
        lineage_extinction_summary(data)
        .join(
            genealogy_nodes(data)
            .group_by("lineage_id")
            .agg(pl.col("generation").max().alias("max_generation")),
            on="lineage_id",
        )
        .collect()
    )


def lineage_trajectories(data: AnalysisRun, ids: tuple[int, ...]) -> pl.DataFrame:
    total = population_stock(data)
    events = lineage_population_series(data, ids).collect()
    for lineage in ids:
        rows = events.filter(pl.col("lineage_id") == lineage)
        seed = rows.filter(pl.col("step") == data.coverage.start_step).select(
            pl.col("step").alias("state_step"), pl.col("population_before").alias(str(lineage))
        )
        rows = rows.select(
            (pl.col("step") + 1).alias("state_step"),
            pl.col("population_after").alias(str(lineage)),
        )
        total = total.join_asof(pl.concat([seed, rows]).sort("state_step"), on="state_step")
        total = total.with_columns(pl.col(str(lineage)).fill_null(0))
    other = pl.col("population")
    for lineage in ids:
        other = other - pl.col(str(lineage))
    total = total.with_columns(other.alias("other"))
    return total.with_columns(
        *(
            pl.when(pl.col("population") > 0)
            .then(pl.col(column) / pl.col("population"))
            .alias(f"fraction_{column}")
            for column in (*map(str, ids), "other")
        )
    )


def draw_lineages(
    axes: list["Axes"],
    data: AnalysisRun,
    summary: pl.DataFrame,
    ids: tuple[int, ...],
    plot: Plot,
) -> None:
    if not data.population_available:
        for axis in axes:
            unavailable(axis, "Genealogia validada necessària")
        return
    series = lineage_trajectories(data, ids)
    limit = plot.config.max_plot_points
    if series.height > limit:
        columns = ["population", *[f"fraction_{item}" for item in (*ids, "other")]]
        per_series = 2 + (limit - 2) // len(columns)
        if per_series < 4:
            chosen = envelope(series["population"].to_numpy(), limit)
        else:
            chosen = np.unique(
                np.concatenate(
                    [envelope(series[column].to_numpy(), per_series) for column in columns]
                )
            )
        series = series[chosen]
    colors = dict(zip(sorted(ids), LINEAGE_COLORS, strict=False))
    for lineage in (*ids, "other"):
        label = "Altres" if lineage == "other" else f"Llinatge {lineage}"
        color = "#666666" if lineage == "other" else colors[int(lineage)]
        plot.series(axes[0], series, "state_step", str(lineage), label, step=True, color=color)
        plot.series(
            axes[1],
            series,
            "state_step",
            f"fraction_{lineage}",
            f"Proporció · {label}",
            step=True,
            color=color,
        )
    axes[0].set(ylabel="Agents vius", xlabel="state_step")
    axes[1].set(ylabel="Proporció", xlabel="state_step", ylim=(-0.03, 1.03))
    for axis, column, label in zip(
        axes[2:],
        ("total_descendants", "duration_observed_steps", "max_generation"),
        ("Descendents observats", "Durada observada (steps)", "Generació màxima"),
        strict=True,
    ):
        selected = summary.filter(pl.col("lineage_id").is_in(ids)).sort("lineage_id")
        labels = [
            f"{lineage}{' †' if extinct else ''}"
            for lineage, extinct in selected.select("lineage_id", "extinction_observed").iter_rows()
        ]
        axis.bar(
            labels,
            selected[column].to_numpy(),
            color=[colors[lineage] for lineage in selected["lineage_id"].to_list()],
        )
        axis.set(ylabel=label, xlabel="Llinatge († extinció observada)")


def render_lineage_summary(
    data: AnalysisRun,
    *,
    summary: pl.DataFrame,
    ids: tuple[int, ...],
    config: TemporalVisualizationConfig = DEFAULT_TEMPORAL_CONFIG,
    plot: Plot | None = None,
) -> "Figure":
    figure = new_figure(config)
    axes = [figure.add_subplot(3, 2, i + 1) for i in range(5)]
    draw_lineages(axes, data, summary, ids, plot or Plot(config))
    finish_axes(axes)
    figure.suptitle(f"Llinatges del prefix observat · {data.run.manifest.status.value}")
    return figure
