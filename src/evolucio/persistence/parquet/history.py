"""Read and verify committed Parquet chunks through a target step."""

from collections.abc import Iterator
from pathlib import Path

import polars as pl

from evolucio.host.recovery_errors import HistoryIntegrityError
from evolucio.persistence.local.artifacts import artifact_path, sha256_file

from .index import CommittedChunk, DatasetIndex
from .schemas import GENEALOGY_COLUMNS, SCHEMAS, STEP_COLUMNS


def prefix_frames(
    source: Path, index: DatasetIndex, step: int
) -> Iterator[tuple[CommittedChunk, dict[str, pl.DataFrame]]]:
    if index.schema_version != 2:
        raise HistoryIntegrityError("legacy index lacks durable chunk coverage")
    parts = {
        name: {part.chunk_index: part for part in ds.parts} for name, ds in index.datasets.items()
    }
    expected_step = 0
    for ordinal, chunk in enumerate(index.chunks):
        if expected_step == step:
            break
        end = chunk.end_step_exclusive
        if (
            chunk.chunk_index != ordinal
            or chunk.start_step != expected_step
            or not expected_step < end <= step
            or set(chunk.counts) != set(SCHEMAS)
        ):
            raise HistoryIntegrityError("missing or invalid committed chunk interval")
        frames: dict[str, pl.DataFrame] = {}
        for name, schema in SCHEMAS.items():
            part = parts[name].get(ordinal)
            frame = pl.DataFrame(schema=schema)
            if part is not None:
                path = artifact_path(source, part.relative_path)
                if path.stat().st_size != part.byte_size or sha256_file(path) != part.sha256:
                    raise HistoryIntegrityError(f"part hash or size differs: {part.relative_path}")
                frame = pl.read_parquet(path)
                steps = frame[STEP_COLUMNS[name]]
                if frame.height != part.row_count or (steps.min(), steps.max()) != (
                    part.min_step,
                    part.max_step,
                ):
                    raise HistoryIntegrityError(f"part statistics differ: {part.relative_path}")
            if (
                frame.schema != schema
                or frame.height != chunk.counts[name]
                or frame.filter(
                    (pl.col("run_id") != index.run_id)
                    | pl.col("run_id").is_null()
                    | ~pl.col(STEP_COLUMNS[name]).is_between(expected_step, end, closed="left")
                ).height
            ):
                raise HistoryIntegrityError(f"invalid {name} data in chunk {ordinal}")
            frames[name] = frame
        interval = index.policy.metrics_interval
        if frames["metrics"]["step"].to_list() != list(
            range(-(-expected_step // interval) * interval, end, interval)
        ):
            raise HistoryIntegrityError("missing or duplicated metric sample")
        if not frames["births"].select(GENEALOGY_COLUMNS).equals(frames["genealogy"]):
            raise HistoryIntegrityError("births/genealogy projection mismatch")
        for event_kind, count_column in (("births", "birth_count"), ("deaths", "death_count")):
            actual = {
                event_step: count
                for event_step, count in frames[event_kind]
                .group_by(STEP_COLUMNS[event_kind])
                .len()
                .iter_rows()
            }
            if any(
                actual.get(metric_step, 0) != count
                for metric_step, count in frames["metrics"].select("step", count_column).iter_rows()
            ):
                raise HistoryIntegrityError(f"{event_kind} count disagrees with sampled metrics")
        yield chunk, frames
        expected_step = end
    if expected_step != step:
        raise HistoryIntegrityError("committed telemetry does not reach checkpoint")
