"""Render the aligned temporal artifacts produced by PR-45."""

# pyright: reportUnknownMemberType=false

from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl

from evolucio.analysis.comparison.compare import COMPARISON_SCHEMA_VERSION
from evolucio.persistence.loaders.registry import read_object

from .temporal import TemporalVisualizationConfig, envelope, finish_axes, new_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure


FLOW_METRICS = {
    "birth_count",
    "death_count",
    "resource_consumed",
    "feeding_energy_gained",
    "gross_energy_cost",
    "basal_energy_cost",
    "movement_energy_cost",
    "feeding_energy_cost",
    "reproduction_energy_cost",
}


def render_experiment_comparison(
    directory: Path,
    config: TemporalVisualizationConfig,
    *,
    points: dict[str, int],
) -> "Figure":
    manifest = read_object(directory / "manifest.json")
    temporal = manifest.get("temporal_analysis")
    if manifest.get("schema_version") != COMPARISON_SCHEMA_VERSION or not isinstance(
        temporal, dict
    ):
        raise ValueError("a PR-45 comparison with aligned temporal artifacts is required")
    metric = cast(dict[str, object], temporal).get("metric_name")
    if not isinstance(metric, str):
        raise ValueError("comparison temporal metric is missing")
    artifacts = manifest.get("artifacts")
    names = ("time_series_summary.parquet", "paired_time_series.parquet")
    if not isinstance(artifacts, list) or any(name not in artifacts for name in names):
        raise ValueError("comparison temporal tables are not registered")
    tables = [pl.read_parquet(directory / name) for name in names]
    cases = sorted({case for frame in tables for case in frame["case_id"].unique().to_list()})
    order = {case: position for position, case in enumerate(cases)}
    figure = new_figure(config)
    axes = [figure.add_subplot(2, 1, i + 1) for i in range(2)]
    for axis, frame, name, count, suffix, title in zip(
        axes,
        tables,
        names,
        ("n_available_runs", "n_pairs_available"),
        ("", "_difference"),
        ("Trajectòries per configuració", "Diferència aparellada respecte del baseline"),
        strict=True,
    ):
        if not frame.height:
            axis.text(0.05, 0.5, "No disponible · cap sèrie elegible", transform=axis.transAxes)
        for case in sorted(frame["case_id"].unique().to_list()):
            subset = frame.filter(pl.col("case_id") == case).sort("step")
            steps = subset["step"].to_numpy()
            median = subset[f"median{suffix}"].to_numpy()
            low = subset[f"q25{suffix}"].to_numpy()
            high = subset[f"q75{suffix}"].to_numpy()
            chosen = envelope(median, config.max_plot_points)
            coordinates = steps + (metric not in FLOW_METRICS and metric != "population_before")
            n = subset[count]
            available = str(n.min()) if n.min() == n.max() else f"{n.min()}-{n.max()}"
            label = f"{case} · n={available}"
            points[f"{name}:{case}"] = len(chosen)
            position = order[case]
            color = f"C{position % 10}"
            axis.vlines(coordinates[chosen], low[chosen], high[chosen], color=color, alpha=0.35)
            axis.plot(
                coordinates[chosen],
                median[chosen],
                linestyle="none",
                marker="o",
                fillstyle="none",
                markersize=max(3, 8 - position * 0.8),
                label=label,
                color=color,
            )
        xlabel = "step · inici de [step, step+1)" if metric in FLOW_METRICS else "state_step"
        axis.set(title=title, ylabel=metric, xlabel=xlabel)
    finish_axes(axes)
    figure.suptitle(f"{metric} · mediana i quartils Q25-Q75 entre llavors o parelles")
    return figure
