"""Offline simulation visualization commands."""

from pathlib import Path
from typing import Annotated

import typer

from evolucio.visualization.types import WorldMode, WorldVisualizationConfig

from .formatting import json_text

visualize_app = typer.Typer(help="Render validated run data and experimental comparisons offline.")
Lineages = Annotated[list[int] | None, typer.Option("--highlight-lineage")]


@visualize_app.command("list")
def list_frames(run_dir: Path) -> None:
    """List the available snapshot steps and original run lifecycle."""
    from evolucio.visualization.export import open_visualization_run

    run = open_visualization_run(run_dir)
    typer.echo(
        json_text(
            {
                "run_id": run.manifest.run_id,
                "run_status": run.manifest.status.value,
                "state_steps": [record.state_step for record in run.list_snapshots()],
            }
        )
    )


@visualize_app.command("world")
def world(
    run_dir: Path,
    state_step: Annotated[int | None, typer.Option(min=0)] = None,
    first: Annotated[bool, typer.Option("--first")] = False,
    latest: Annotated[bool, typer.Option("--latest")] = False,
    mode: Annotated[WorldMode, typer.Option()] = WorldMode.RESOURCES,
    output: Annotated[Path | None, typer.Option()] = None,
    highlight_lineage: Lineages = None,
) -> None:
    """Export a PNG for an exact, first, or latest available snapshot."""
    from evolucio.visualization.export import export_visualization, open_visualization_run

    config = WorldVisualizationConfig(
        mode=mode, highlighted_lineage_ids=tuple(highlight_lineage or ())
    )
    typer.echo(
        export_visualization(
            open_visualization_run(run_dir),
            config=config,
            output=output,
            state_step=state_step,
            first=first,
            latest=latest,
        )
    )


@visualize_app.command("animate")
def animate(
    run_dir: Path,
    mode: Annotated[WorldMode, typer.Option()] = WorldMode.RESOURCES,
    output: Annotated[Path | None, typer.Option()] = None,
    start_step: Annotated[int | None, typer.Option(min=0)] = None,
    end_step: Annotated[int | None, typer.Option(min=0)] = None,
    snapshot_stride: Annotated[int, typer.Option(min=1)] = 1,
    max_frames: Annotated[int, typer.Option(min=1)] = 100,
    fps: Annotated[int, typer.Option(min=1)] = 5,
    with_timeline: Annotated[bool, typer.Option("--with-timeline")] = False,
    highlight_lineage: Lineages = None,
) -> None:
    """Export a GIF with uniform playback of selected existing snapshots."""
    from evolucio.visualization.animation import AnimationConfig
    from evolucio.visualization.export import export_visualization, open_visualization_run

    config = WorldVisualizationConfig(
        mode=mode, highlighted_lineage_ids=tuple(highlight_lineage or ())
    )
    animation = AnimationConfig(start_step, end_step, snapshot_stride, max_frames, fps)
    typer.echo(
        export_visualization(
            open_visualization_run(run_dir),
            config=config,
            output=output,
            animation=animation,
            with_timeline=with_timeline,
        )
    )


@visualize_app.command("metrics")
def metrics(
    run_dir: Path,
    output: Annotated[Path | None, typer.Option("--output-dir")] = None,
    window_steps: Annotated[int, typer.Option(min=1)] = 100,
    max_plot_points: Annotated[int, typer.Option(min=4)] = 2000,
) -> None:
    from evolucio.visualization.reports import export_report
    from evolucio.visualization.temporal import TemporalVisualizationConfig

    config = TemporalVisualizationConfig(window_steps=window_steps, max_plot_points=max_plot_points)
    typer.echo(export_report(run_dir, "metrics", output=output, config=config))


@visualize_app.command("lineages")
def lineages(
    run_dir: Path,
    output: Annotated[Path | None, typer.Option("--output-dir")] = None,
    top_k: Annotated[int, typer.Option(min=1, max=8)] = 5,
    rank: Annotated[str, typer.Option("--rank")] = "descendants",
    highlight_lineage: Lineages = None,
) -> None:
    from evolucio.visualization.lineages import LineageRank
    from evolucio.visualization.reports import export_report
    from evolucio.visualization.temporal import TemporalVisualizationConfig

    config = TemporalVisualizationConfig(max_highlighted_lineages=top_k)
    typer.echo(
        export_report(
            run_dir,
            "lineages",
            output=output,
            config=config,
            rank=LineageRank(rank),
            explicit=tuple(highlight_lineage or ()),
        )
    )


@visualize_app.command("summary")
def summary(
    run_dir: Path,
    output: Annotated[Path | None, typer.Option("--output-dir")] = None,
    window_steps: Annotated[int, typer.Option(min=1)] = 100,
) -> None:
    from evolucio.visualization.reports import export_report
    from evolucio.visualization.temporal import TemporalVisualizationConfig

    typer.echo(
        export_report(
            run_dir,
            "summary",
            output=output,
            config=TemporalVisualizationConfig(window_steps=window_steps),
        )
    )


@visualize_app.command("comparison")
def comparison(
    comparison_dir: Path,
    output: Annotated[Path | None, typer.Option("--output-dir")] = None,
) -> None:
    from evolucio.visualization.reports import export_report

    typer.echo(export_report(comparison_dir, "comparison", output=output))
