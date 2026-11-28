"""Distributions of observed lifecycle outcomes."""

# pyright: reportUnknownMemberType=false

from typing import TYPE_CHECKING

import polars as pl

from evolucio.analysis.mortality import death_age_histogram
from evolucio.analysis.offspring import offspring_distribution
from evolucio.analysis.survival import survival_curve
from evolucio.analysis.windows import AnalysisRun

from .temporal import Plot, TemporalVisualizationConfig, finish_axes, new_figure, unavailable

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def render_distribution(
    data: AnalysisRun,
    kind: str,
    config: TemporalVisualizationConfig,
    plot: Plot,
) -> "Figure":
    figure = new_figure(config)
    axis = figure.add_subplot()
    if kind == "death-age":
        maximum = data.run.config.evolution.max_age
        width = max(1, (maximum + 19) // 20)
        edges = range(0, maximum + width, width)
        histogram = death_age_histogram(data, edges).collect()
        labels = [
            f"<{high:g}"
            if low is None
            else (f"≥{low:g}" if high is None else f"[{low:g}, {high:g})")
            for low, high in histogram.select("lower_inclusive", "upper_exclusive").iter_rows()
        ]
        axis.bar(labels, histogram["count"].to_numpy())
        axis.tick_params(axis="x", rotation=55)
        axis.set(xlabel="Edat observada en morir (steps)", ylabel="Agents morts")
    elif not data.population_available:
        unavailable(axis, "Cens inicial i genealogia validats necessaris")
    elif kind == "offspring-distribution":
        result = offspring_distribution(data)
        frame = result.histogram.collect()
        axis.bar(frame["offspring_count"].to_numpy(), frame["agent_count"].to_numpy())
        dead = result.summary["agents_dead_without_offspring"]
        censored = result.summary["agents_alive_without_offspring_observed"]
        axis.set(
            xlabel="Fills directes observats",
            ylabel="Agents",
            title=f"Sense fills observats · morts {dead} · vius censurats {censored}",
        )
    else:
        curve = survival_curve(data).collect()
        probability = curve.select("age", "survival_probability")
        if curve.height and curve["age"][0] > 0:
            probability = pl.concat(
                [
                    pl.DataFrame(
                        {"age": [0], "survival_probability": [1.0]}, schema=probability.schema
                    ),
                    probability,
                ]
            )
        plot.series(axis, probability, "age", "survival_probability", "Kaplan-Meier", step=True)
        censored = curve.filter(pl.col("censored_count") > 0)
        if censored.height:
            plot.series(
                axis, censored, "age", "survival_probability", "Censura (vius)", sampled=True
            )
        axis.set(xlabel="Edat observada (steps)", ylabel="Probabilitat descriptiva", ylim=(0, 1.05))
    finish_axes([axis])
    figure.suptitle(f"{kind} · prefix observat · {data.run.manifest.status.value}")
    return figure
