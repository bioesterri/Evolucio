"""Static ecological and evolutionary reports."""

# pyright: reportUnknownMemberType=false

from typing import TYPE_CHECKING

import polars as pl

from evolucio.analysis.summary import RunAnalysisResult
from evolucio.analysis.windows import AnalysisRun

from .lineages import draw_lineages
from .temporal import MetricPlots, Plot, TemporalVisualizationConfig, finish_axes, new_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def render_run_summary(
    data: AnalysisRun,
    summary: RunAnalysisResult,
    *,
    evolutionary: bool,
    lineages: pl.DataFrame,
    ids: tuple[int, ...],
    config: TemporalVisualizationConfig,
    plot: Plot,
) -> "Figure":
    figure = new_figure(config)
    axes = [figure.add_subplot(4, 2, i + 1) for i in range(8 if evolutionary else 7)]
    metrics = MetricPlots(data, config)
    if evolutionary:
        metrics.draw("diversity", axes[:3], plot)
        draw_lineages(axes[3:], data, lineages, ids, plot)
    else:
        metrics.draw("population", axes[:1], plot)
        metrics.draw("births-deaths", axes[1:2], plot)
        metrics.draw("energy", axes[2:5], plot)
        metrics.draw("resources", axes[5:], plot)
    finish_axes(axes)
    label = "Resum evolutiu" if evolutionary else "Resum ecològic"
    manifest = data.run.manifest
    if summary.run_status != "completed":
        label += " parcial"
    coverage = summary.coverage
    population = summary.population_summary
    births = population.births_total if population else "No disponible"
    deaths = summary.mortality_summary.deaths_total
    census = (
        f"{population.initial_population} → {population.final_population}"
        if population
        else "No disponible"
    )
    extinction = (
        "No disponible"
        if population is None
        else population.extinction_state_step
        if population.population_extinct
        else "No observada"
    )
    life = (
        f"{lineages.filter(pl.col('alive_final') > 0).height} actius"
        f" · generació màxima {lineages['max_generation'].max()}"
        if lineages.height
        else "Llinatges: No disponible"
    )
    tracking = data.run.tracking
    experiment = f" · experiment {tracking.evolucio_experiment_id}" if tracking else ""
    figure.suptitle(
        f"{label} · {summary.run_status} · llavor {manifest.seed}\n"
        f"{summary.run_id}{experiment}\n"
        f"Prefix [{coverage.start_step}, {coverage.end_step_exclusive}) · població {census}"
        f" · naixements {births} · morts {deaths}\n{life} · extinció {extinction}",
        fontsize=10,
    )
    return figure
