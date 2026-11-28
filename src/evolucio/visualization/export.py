"""Verify snapshot sources and publish derived visualization provenance."""

from collections.abc import Iterator
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from evolucio.host.dto import SimulationSnapshotDTO
from evolucio.persistence.loaders.run_data import RunData, read_run_metadata
from evolucio.persistence.local.artifacts import (
    artifact_path,
    atomic_write_text,
    json_text,
    sha256_file,
)
from evolucio.persistence.local.manifest import RunStatus, utc_now
from evolucio.persistence.local.ownership import run_ownership
from evolucio.persistence.local.verification import verify_local_run
from evolucio.persistence.zarr.index import INDEX_PATH, SnapshotRecord
from evolucio.persistence.zarr.storage import read_metadata

from .animation import MAX_GIF_PIXELS, AnimationConfig, save_world_animation
from .types import WorldMetadata, WorldVisualizationConfig
from .world import save_world_frame


def open_visualization_run(run_dir: Path) -> RunData:
    with run_ownership(run_dir) as writer:
        if writer == "active":
            raise ValueError("a writer is active for this run")
        run = read_run_metadata(run_dir)
        if run.manifest.status in (RunStatus.CREATED, RunStatus.RUNNING):
            raise ValueError("visualization requires a completed, failed or stopped run")
        report = verify_local_run(
            run.path,
            nested=False,
            artifact_paths=frozenset((run.manifest.config_artifact, INDEX_PATH)),
        )
        if not report.ok:
            paths = (*report.missing_artifacts, *report.hash_mismatches, *report.invalid_paths)
            raise ValueError(f"source artifact integrity check failed: {', '.join(paths)}")
    return run


def select_frame(
    run: RunData, *, state_step: int | None = None, first: bool = False, latest: bool = False
) -> SnapshotRecord:
    if sum((state_step is not None, first, latest)) > 1:
        raise ValueError("choose only one of state_step, first and latest")
    records = run.list_snapshots()
    if records and state_step is None:
        return records[0] if first else records[-1]
    for record in records:
        if record.state_step == state_step:
            return record
    raise ValueError(f"snapshot {state_step} unavailable; available state_steps: {_steps(records)}")


def _steps(records: tuple[SnapshotRecord, ...]) -> list[int]:
    return [record.state_step for record in records]


def select_animation(run: RunData, animation: AnimationConfig) -> tuple[SnapshotRecord, ...]:
    records = run.list_snapshots()
    eligible = [
        record
        for record in records
        if (animation.start_step is None or record.state_step >= animation.start_step)
        and (animation.end_step is None or record.state_step <= animation.end_step)
    ]
    sampled = eligible[:: animation.snapshot_stride]
    limit = animation.max_frames
    if len(sampled) > limit and limit > 1:
        sampled[-1] = eligible[-1]
        sampled = [sampled[i * (len(sampled) - 1) // (limit - 1)] for i in range(limit)]
    selected = tuple(sampled[:limit])
    if not selected:
        raise ValueError(f"no snapshots in range; available state_steps: {_steps(records)}")
    return selected


def _snapshots(
    run: RunData, records: tuple[SnapshotRecord, ...]
) -> Iterator[SimulationSnapshotDTO]:
    for record in records:
        header = read_metadata(artifact_path(run.path, record.relative_path))
        for name, expected in (
            ("run_id", run.manifest.run_id),
            ("config_hash", run.manifest.config_hash),
            ("compile_signature", run.manifest.compile_signature),
            ("state_step", record.state_step),
            ("created_at_utc", record.created_at_utc),
            ("width", run.config.world.width),
            ("height", run.config.world.height),
        ):
            if header.get(name) != expected:
                raise ValueError(f"snapshot {record.state_step}: incompatible {name}")
        try:
            snapshot = run.load_snapshot(record.state_step)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{record.relative_path}: {exc}") from exc
        yield snapshot


def export_visualization(
    run: RunData,
    *,
    config: WorldVisualizationConfig,
    output: Path | None = None,
    state_step: int | None = None,
    first: bool = False,
    latest: bool = False,
    animation: AnimationConfig | None = None,
    with_timeline: bool = False,
) -> Path:
    """Export a PNG or GIF and its versioned manifest outside the source run."""
    if with_timeline and animation is None:
        raise ValueError("a population timeline requires animation")
    if with_timeline:
        config = replace(config, figure_width=max(12, config.figure_width))
    frame_cap = None
    if animation is None:
        records = (select_frame(run, state_step=state_step, first=first, latest=latest),)
    else:
        pixels = int(config.figure_width * config.dpi) * int(config.figure_height * config.dpi)
        frame_cap = min(animation.max_frames, MAX_GIF_PIXELS // pixels)
        records = select_animation(run, replace(animation, max_frames=frame_cap))
    steps = _steps(records)
    intervals = [right - left for left, right in pairwise(steps)]
    timeline = None
    temporal_context: dict[str, object] = {}
    if with_timeline:
        from evolucio.analysis.types import ANALYSIS_SCHEMAS, AnalysisUnavailableError
        from evolucio.analysis.windows import validated

        from .lineages import LineageRank, lineage_table, select_lineages
        from .temporal import DEFAULT_TEMPORAL_CONFIG, REDUCTION_METHOD, population_stock
        from .timeline import PopulationTimeline

        policy = DEFAULT_TEMPORAL_CONFIG
        sampled_population = False
        try:
            if run.parquet is None:
                raise AnalysisUnavailableError("confirmed Parquet coverage is unavailable")
            data = validated(run)
        except AnalysisUnavailableError as exc:
            import polars as pl

            stock = pl.DataFrame(schema={"state_step": pl.Int64, "population": pl.Int64})
            temporal_context["timeline_unavailable"] = str(exc)
        else:
            stock = population_stock(data)
            sampled_population = not data.population_available and data.metrics_interval > 1
            if data.population_available:
                lineages = select_lineages(
                    lineage_table(data),
                    max(policy.max_highlighted_lineages, len(config.highlighted_lineage_ids)),
                    config.highlighted_lineage_ids,
                    LineageRank.DESCENDANTS,
                )
                config = replace(config, highlighted_lineage_ids=lineages)
            temporal_context.update(
                coverage=asdict(data.coverage),
                analysis_schemas=ANALYSIS_SCHEMAS,
                analysis_input_hashes={
                    **{
                        artifact.relative_path: artifact.sha256
                        for artifact in run.manifest.artifacts
                    },
                    **{
                        part.relative_path: part.sha256
                        for dataset in (run.parquet.datasets.values() if run.parquet else ())
                        for part in dataset.parts
                    },
                },
            )
        timeline = PopulationTimeline(
            stock,
            policy,
            steps[0],
            steps[-1],
            len(set(intervals)) > 1,
            sampled=sampled_population,
            capacity=run.config.population.max_agents,
        )
        temporal_context.update(
            timeline_config=asdict(policy),
            timeline_population_sampled=sampled_population,
            timeline_plot_reduction=REDUCTION_METHOD,
            timeline_represented_points=timeline.display_stock.height,
            irregular_snapshot_intervals=timeline.irregular,
            source_manifest_sha256=sha256_file(run.path / "manifest.json"),
        )
    visualization_id = str(uuid4())
    extension = ".gif" if animation else ".png"
    filename = "world-animation.gif" if animation else f"world-step-{records[0].state_step:09d}.png"
    if output is None:
        output = Path("visualizations") / visualization_id / filename
        manifest_name = "manifest.json"
    else:
        manifest_name = f"{output.name}.manifest.json"
    if output.suffix.lower() != extension:
        raise ValueError(f"output file must have a {extension} extension")
    parent = output.parent.resolve()
    target = parent / output.name
    if parent.is_relative_to(run.path):
        raise ValueError("visualization output must be outside the source run")
    manifest_target = parent / manifest_name
    for path in (target, manifest_target):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    parent.mkdir(parents=True, exist_ok=True)

    manifest, world, energy = run.manifest, run.config.world, run.config.energy
    metadata = WorldMetadata(
        manifest.run_id,
        world.resource_capacity,
        energy.death_threshold,
        energy.max_energy,
        boundary_mode=world.boundary_mode,
        case_id=manifest.case_id,
        seed=manifest.seed,
        run_status=manifest.status.value,
        root_run_id=run.recovery.root_run_id if run.recovery else manifest.run_id,
        experiment_id=run.tracking.evolucio_experiment_id if run.tracking else None,
    )
    with TemporaryDirectory(dir=parent) as scratch:
        staged = Path(scratch) / target.name
        staged_manifest = Path(scratch) / manifest_name
        snapshots = _snapshots(run, records)
        if animation is None:
            save_world_frame(next(snapshots), staged, config=config, metadata=metadata)
        else:
            save_world_animation(
                snapshots,
                staged,
                config=config,
                metadata=metadata,
                animation=animation,
                timeline=timeline,
            )
        atomic_write_text(
            staged_manifest,
            json_text(
                {
                    "visualization_id": visualization_id,
                    "source_run_id": metadata.run_id,
                    "root_run_id": metadata.root_run_id,
                    "source_experiment_id": metadata.experiment_id,
                    "source_run_status": metadata.run_status,
                    "source_config_hash": manifest.config_hash,
                    "source_snapshot_steps": steps,
                    "source_snapshot_hashes": {str(r.state_step): r.sha256 for r in records},
                    "visualization_schema_version": 2 if animation else 1,
                    "visualization_config": asdict(config),
                    "renderer_version": version("matplotlib"),
                    "gif_encoder_version": version("Pillow") if animation else None,
                    "animation_config": asdict(animation) if animation else None,
                    "playback": "uniform_per_frame" if animation else None,
                    "snapshot_step_intervals": intervals,
                    **(
                        {
                            "effective_frame_cap": frame_cap,
                            "selection_method": "stride_then_evenly_spaced_capture_indices",
                        }
                        if animation
                        else {}
                    ),
                    **temporal_context,
                    "created_at_utc": utc_now(),
                    "files": {target.name: sha256_file(staged)},
                }
            ),
        )
        target.hardlink_to(staged)
        try:
            manifest_target.hardlink_to(staged_manifest)
        except BaseException:
            target.unlink()
            raise
    return target
