"""Read-only catalog of immutable Zarr captures."""

from pathlib import Path
from typing import Literal, cast

from pydantic import Field

from evolucio.persistence.loaders.registry import CHECKPOINT, SNAPSHOT, ZARR, identify, read_object
from evolucio.persistence.local.artifacts import artifact_path

from .schemas import StrictModel, ZarrCapturePolicy

INDEX_PATH = "artifacts/zarr/index.json"


class CaptureRecord(StrictModel):
    state_step: int = Field(ge=0)
    relative_path: str
    byte_size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at_utc: str


class CheckpointRecord(CaptureRecord):
    kind: Literal["checkpoint"] = "checkpoint"
    committed_telemetry_end_step: int | None = None
    telemetry_prefix_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    schema_version: Literal[1] = 1


class SnapshotRecord(CaptureRecord):
    kind: Literal["snapshot"] = "snapshot"
    schema_version: Literal[1] = 1


class ZarrIndex(StrictModel):
    schema_version: Literal[1, 2] = 1
    run_id: str
    config_hash: str
    compile_signature: str
    policy: ZarrCapturePolicy
    complete: bool = False
    checkpoints: list[CheckpointRecord] = Field(default_factory=lambda: list[CheckpointRecord]())
    snapshots: list[SnapshotRecord] = Field(default_factory=lambda: list[SnapshotRecord]())


def capture_path(kind: str, step: int) -> str:
    if kind not in ("checkpoint", "snapshot") or type(step) is not int or step < 0:
        raise ValueError("invalid capture identity")
    return f"artifacts/zarr/{kind}s/step-{step:09d}.zarr"


def load_index(run_dir: Path) -> ZarrIndex:
    path = artifact_path(run_dir, INDEX_PATH)
    raw = read_object(path)
    identify(raw, ZARR)
    for key, name in (("checkpoints", CHECKPOINT), ("snapshots", SNAPSHOT)):
        records = raw.get(key)
        if isinstance(records, list):
            for record in cast(list[object], records):
                if isinstance(record, dict):
                    identify(cast(dict[str, object], record), name)
    index = ZarrIndex.model_validate_json(path.read_bytes())
    for checkpoint in index.checkpoints:
        end = checkpoint.committed_telemetry_end_step
        digest = checkpoint.telemetry_prefix_digest
        if (end is None) != (digest is None) or (
            end is not None and (index.schema_version == 1 or end != checkpoint.state_step)
        ):
            raise ValueError("invalid checkpoint telemetry commitment")
    for kind, records in (("checkpoint", index.checkpoints), ("snapshot", index.snapshots)):
        steps: list[int] = []
        for record in records:
            if record.relative_path != capture_path(kind, record.state_step):
                raise ValueError("invalid capture path")
            artifact_path(run_dir, record.relative_path)
            steps.append(record.state_step)
        if steps != sorted(set(steps)):
            raise ValueError("capture steps must be ordered and unique")
    return index


def latest_checkpoint(run_dir: Path) -> CheckpointRecord | None:
    if not artifact_path(run_dir, INDEX_PATH).exists():
        return None
    records = load_index(run_dir).checkpoints
    return records[-1] if records else None


def list_snapshots(run_dir: Path) -> tuple[SnapshotRecord, ...]:
    if not artifact_path(run_dir, INDEX_PATH).exists():
        return ()
    return tuple(load_index(run_dir).snapshots)


def indexed_record_for_store(path: Path) -> CheckpointRecord | SnapshotRecord | None:
    """Return only a matching indexed identity; never adopt a filesystem orphan."""
    resolved = path.resolve()
    if len(resolved.parents) < 4:
        return None
    run_dir = resolved.parents[3]
    if not artifact_path(run_dir, INDEX_PATH).is_file():
        return None
    relative = resolved.relative_to(run_dir).as_posix()
    index = load_index(run_dir)
    return next(
        (
            record
            for record in (*index.checkpoints, *index.snapshots)
            if record.relative_path == relative
        ),
        None,
    )
