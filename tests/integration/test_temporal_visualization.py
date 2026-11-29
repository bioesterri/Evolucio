"""Check temporal figures against a persisted real trajectory."""

import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
from PIL import Image

from evolucio.analysis.windows import validated
from evolucio.persistence.loaders.run_data import read_run_metadata
from evolucio.persistence.local.artifacts import sha256_file
from evolucio.visualization.animation import AnimationConfig
from evolucio.visualization.export import export_visualization, select_animation
from evolucio.visualization.lineages import lineage_trajectories
from evolucio.visualization.reports import export_report
from evolucio.visualization.temporal import DEFAULT_TEMPORAL_CONFIG, population_stock
from evolucio.visualization.timeline import PopulationTimeline
from evolucio.visualization.types import WorldVisualizationConfig
from evolucio.visualization.world import render_world
from tests.unit.visualization.test_world import METADATA

ARCHIVE = Path("tests/fixtures/persistence/recorded-run-pr41.zip")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(tmp_path)
    return next(tmp_path.iterdir())


def test_population_alignment_and_other_denominator(source: Path) -> None:
    data = validated(read_run_metadata(source))
    stocks = population_stock(data)
    points = lineage_trajectories(data, (0,))
    assert stocks["state_step"][0] == 0
    assert stocks["state_step"][-1] == data.coverage.end_step_exclusive
    assert points.filter(pl.col("population") > 0).select(
        (pl.col("fraction_0") + pl.col("fraction_other")).alias("fraction")
    )["fraction"].to_list() == pytest.approx([1.0] * stocks.height)
    record = data.run.list_snapshots()[-1]
    snapshot = data.run.load_snapshot(record.state_step)
    figure = render_world(snapshot, metadata=METADATA)
    timeline = PopulationTimeline(stocks, DEFAULT_TEMPORAL_CONFIG, 0, record.state_step, False)
    timeline.draw(figure, snapshot)
    np.testing.assert_array_equal(
        figure.axes[-1].collections[0].get_offsets(),
        [[snapshot.state_step, snapshot.population.alive_count]],
    )
    figure.clear()


@pytest.mark.functional_e2e
def test_visual_exports_leave_source_unchanged(source: Path, tmp_path: Path) -> None:
    def hashes() -> dict[Path, str]:
        return {file: sha256_file(file) for file in source.rglob("*") if file.is_file()}

    original = hashes()
    output = export_report(source, "summary", output=tmp_path / "summary")
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["source_run_id"] == source.name
    assert manifest["highlighted_lineage_ids"]
    for name, digest in manifest["files"].items():
        assert sha256_file(output / name) == digest
        with Image.open(output / name) as image:
            assert image.format == "PNG"
            image.verify()
    with pytest.raises(FileExistsError):
        export_report(source, "summary", output=output)
    with pytest.raises(ValueError, match="outside the source"):
        export_report(source, "lineages", output=source / "derived")
    lineages = export_report(source, "lineages", output=tmp_path / "lineages", explicit=(0,))
    selected = json.loads((lineages / "manifest.json").read_bytes())
    assert selected["highlighted_lineage_ids"] == [0]
    assert selected["lineage_selection"] == "explicit"
    run = read_run_metadata(source)
    target = export_visualization(
        run,
        animation=AnimationConfig(),
        config=WorldVisualizationConfig(),
        with_timeline=True,
        output=tmp_path / "timeline.gif",
    )
    with Image.open(target) as image:
        assert image.format == "GIF"
    assert hashes() == original


def test_frame_cap_preserves_temporal_endpoints(source: Path) -> None:
    run = read_run_metadata(source)
    assert run.zarr is not None
    (template,) = run.list_snapshots()
    run.zarr.snapshots[:] = [
        template.model_copy(update={"state_step": step}) for step in (3, 4, 8, 15, 20, 25)
    ]
    frames = select_animation(run, AnimationConfig(snapshot_stride=2, max_frames=2))
    assert [record.state_step for record in frames] == [3, 25]


def test_metrics_export_and_comparison_with_distinct_seed_counts(
    source: Path, tmp_path: Path
) -> None:
    from evolucio.analysis.comparison.temporal import paired_time_series, summarize_time_series
    from evolucio.visualization.comparison import render_experiment_comparison

    metrics = export_report(source, "metrics", output=tmp_path / "metrics")
    manifest = json.loads((metrics / "manifest.json").read_bytes())
    assert set(manifest["files"]) == {
        "population.png",
        "births-deaths.png",
        "energy.png",
        "resources.png",
        "mortality.png",
        "diversity.png",
        "environment.png",
        "death-age.png",
        "offspring-distribution.png",
        "survival.png",
    }
    comparison = tmp_path / "comparison"
    comparison.mkdir()
    series = pl.LazyFrame(
        {
            "case_id": ["base", "base", "variant", "base", "base", "variant"],
            "seed": [2, 7, 2, 2, 7, 2],
            "step": [0, 0, 0, 1, 1, 1],
            "value": [4.0, 8.0, 7.0, 5.0, 7.0, 9.0],
        }
    )
    tables = {
        "time_series_summary.parquet": summarize_time_series(series),
        "paired_time_series.parquet": paired_time_series(series, "base"),
    }
    for name, table in tables.items():
        table.sink_parquet(comparison / name)
    (comparison / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "temporal_analysis": {"metric_name": "population_after"},
                "artifacts": list(tables),
            }
        )
    )
    figure = render_experiment_comparison(comparison, DEFAULT_TEMPORAL_CONFIG, points={})
    assert "n=2" in figure.axes[0].lines[0].get_label()
    assert "n=1" in figure.axes[1].lines[0].get_label()
    np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), [1, 2])
    np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), [3, 4])
    figure.clear()
    output = export_report(comparison, "comparison", output=tmp_path / "figure")
    assert (output / "comparison.png").is_file()


def test_temporal_cli_passes_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from evolucio.cli.main import app
    from evolucio.visualization import reports

    calls: list[tuple[Path, str, dict[str, object]]] = []

    def fake_export(source: Path, kind: str, **options: object) -> Path:
        calls.append((source, kind, options))
        return tmp_path

    monkeypatch.setattr(reports, "export_report", fake_export)
    runner = CliRunner()
    for command, options in (
        ("metrics", ["--window-steps", "5"]),
        ("lineages", ["--rank", "duration", "--highlight-lineage", "2"]),
        ("summary", ["--window-steps", "7"]),
        ("comparison", []),
    ):
        result = runner.invoke(app, ["visualize", command, "source", *options])
        assert result.exit_code == 0, result.output or result.exception
    assert [kind for _, kind, _ in calls] == ["metrics", "lineages", "summary", "comparison"]
    assert calls[1][2]["explicit"] == (2,)


def test_timeline_falls_back_to_snapshot_without_telemetry(source: Path, tmp_path: Path) -> None:
    run = replace(read_run_metadata(source), parquet=None)
    output = tmp_path / "snapshot-only.gif"
    export_visualization(
        run,
        config=WorldVisualizationConfig(),
        animation=AnimationConfig(),
        output=output,
        with_timeline=True,
    )
    report = json.loads(output.with_suffix(".gif.manifest.json").read_bytes())
    assert report["timeline_represented_points"] == 0
    assert "Parquet coverage" in report["timeline_unavailable"]
    with pytest.raises(ValueError, match="requires animation"):
        export_visualization(run, config=WorldVisualizationConfig(), with_timeline=True)


@pytest.mark.parametrize(
    ("version", "temporal", "artifacts", "message"),
    [
        (2, {}, [], "PR-45"),
        (1, {}, [], "metric is missing"),
        (1, {"metric_name": "population_after"}, [], "not registered"),
    ],
)
def test_comparison_requires_registered_temporal_tables(
    tmp_path: Path, version: int, temporal: dict[str, str], artifacts: list[str], message: str
) -> None:
    from evolucio.visualization.comparison import render_experiment_comparison

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": version,
                "temporal_analysis": temporal,
                "artifacts": artifacts,
            }
        )
    )
    with pytest.raises(ValueError, match=message):
        render_experiment_comparison(tmp_path, DEFAULT_TEMPORAL_CONFIG, points={})
