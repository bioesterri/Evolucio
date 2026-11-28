"""Publish a set of visual artifacts and the analytical source identities."""

# pyright: reportUnknownMemberType=false

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from evolucio.analysis.summary import analyze_run
from evolucio.analysis.types import ANALYSIS_SCHEMAS, AnalysisPolicy
from evolucio.analysis.windows import validated
from evolucio.persistence.loaders.registry import read_object
from evolucio.persistence.loaders.run_data import read_run_metadata
from evolucio.persistence.local.artifacts import atomic_write_text, json_text, sha256_file
from evolucio.persistence.local.manifest import utc_now

from .comparison import render_experiment_comparison
from .distributions import render_distribution
from .lineages import LineageRank, lineage_table, render_lineage_summary, select_lineages
from .summary import render_run_summary
from .temporal import (
    DEFAULT_TEMPORAL_CONFIG,
    PANEL_COUNTS,
    REDUCTION_METHOD,
    Plot,
    TemporalVisualizationConfig,
    render_metric_series,
)


def export_report(
    source: Path,
    kind: str,
    *,
    output: Path | None = None,
    config: TemporalVisualizationConfig = DEFAULT_TEMPORAL_CONFIG,
    explicit: tuple[int, ...] = (),
    rank: LineageRank = LineageRank.DESCENDANTS,
) -> Path:
    source = source.resolve()
    identity = str(uuid4())
    target = (output or Path("visualizations") / identity).resolve()
    if target.is_relative_to(source):
        raise ValueError("visualization output must be outside the source directory")
    if target.exists():
        raise FileExistsError(target)
    context: dict[str, object] = {}
    data = None
    summary = None
    table = pl.DataFrame()
    ids: tuple[int, ...] = ()
    if kind == "comparison":
        manifest = read_object(source / "manifest.json")
        context.update(
            source_comparison_id=manifest.get("comparison_id"),
            source_experiment_id=manifest.get("experiment_id"),
            source_runs=manifest.get("sources"),
            analytical_schemas=manifest.get("analysis_schema_versions"),
            temporal_analysis=manifest.get("temporal_analysis"),
            coverage=manifest.get("coverage"),
            source_hashes={
                name: sha256_file(source / name)
                for name in (
                    "manifest.json",
                    "time_series_summary.parquet",
                    "paired_time_series.parquet",
                )
            },
        )
        names = ("comparison",)
    else:
        data = validated(read_run_metadata(source))
        run = data.run
        context.update(
            source_run_id=run.manifest.run_id,
            root_run_id=run.recovery.root_run_id if run.recovery else run.manifest.run_id,
            source_experiment_id=run.tracking.evolucio_experiment_id if run.tracking else None,
            source_run_status=run.manifest.status.value,
            source_config_hash=run.manifest.config_hash,
            analytical_schemas={**ANALYSIS_SCHEMAS, "lineage_genetic_analysis": 1},
            coverage=asdict(data.coverage),
            metrics_interval=data.metrics_interval,
            source_hashes={
                "manifest.json": sha256_file(source / "manifest.json"),
                **{artifact.relative_path: artifact.sha256 for artifact in run.manifest.artifacts},
                **{
                    part.relative_path: part.sha256
                    for dataset in (run.parquet.datasets.values() if run.parquet else ())
                    for part in dataset.parts
                },
                **{
                    item.relative_path: item.sha256
                    for item in (*run.list_snapshots(), *run.list_checkpoints())
                },
            },
        )
        if kind in {"lineages", "summary"} and data.population_available:
            table = lineage_table(data)
            ids = select_lineages(table, config.max_highlighted_lineages, explicit, rank)
        if kind == "summary":
            summary = analyze_run(data, policy=AnalysisPolicy(window_steps=config.window_steps))
            context["unavailable_metrics"] = summary.unavailable_metrics
        names = {
            "metrics": (*PANEL_COUNTS, "death-age", "offspring-distribution", "survival"),
            "lineages": ("lineages",),
            "summary": ("ecological-summary", "evolutionary-summary"),
        }[kind]
    context.update(
        visualization_id=identity,
        visualization_schema_version=1,
        kind=kind,
        visualization_config=asdict(config),
        highlighted_lineage_ids=ids,
        lineage_selection="explicit" if explicit else rank.value,
        plot_reduction=REDUCTION_METHOD,
        created_at_utc=utc_now(),
        renderer_version=version("matplotlib"),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        stage = Path(scratch)
        plots: dict[str, dict[str, int]] = {}
        files: dict[str, str] = {}
        for name in names:
            plot = Plot(config)
            if data is None:
                figure = render_experiment_comparison(source, config, points=plot.points)
            elif name in PANEL_COUNTS:
                figure = render_metric_series(data, name, config=config, plot=plot)
            elif name == "lineages":
                figure = render_lineage_summary(
                    data, summary=table, ids=ids, config=config, plot=plot
                )
            elif summary is not None:
                figure = render_run_summary(
                    data,
                    summary,
                    evolutionary=name == "evolutionary-summary",
                    lineages=table,
                    ids=ids,
                    config=config,
                    plot=plot,
                )
            else:
                figure = render_distribution(data, name, config, plot)
            filename = f"{name}.png"
            try:
                figure.savefig(stage / filename, format="png", dpi=config.dpi)
            finally:
                figure.clear()
            files[filename] = sha256_file(stage / filename)
            plots[name] = plot.points
        atomic_write_text(
            stage / "manifest.json",
            json_text(
                {
                    **context,
                    "files": files,
                    "represented_points": plots,
                }
            ),
        )
        target.mkdir()
        try:
            for path in stage.iterdir():
                (target / path.name).hardlink_to(path)
        except BaseException:
            rmtree(target)
            raise
    return target
