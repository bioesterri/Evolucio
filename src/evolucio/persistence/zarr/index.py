"""Atomic updates and checkpoint-only retention for the Zarr catalog."""

import shutil
from pathlib import Path

from evolucio.persistence.local.artifacts import artifact_path, atomic_write_text, json_text
from evolucio.persistence.local.recorder import LocalRunRecorder

from .catalog import INDEX_PATH as INDEX_PATH
from .catalog import CaptureRecord as CaptureRecord
from .catalog import CheckpointRecord as CheckpointRecord
from .catalog import SnapshotRecord as SnapshotRecord
from .catalog import ZarrIndex as ZarrIndex
from .catalog import capture_path as capture_path
from .catalog import indexed_record_for_store as indexed_record_for_store
from .catalog import latest_checkpoint as latest_checkpoint
from .catalog import list_snapshots as list_snapshots
from .catalog import load_index as load_index
from .schemas import DEFAULT_ZARR_POLICY, ZarrCapturePolicy


def save_index(run_dir: Path, index: ZarrIndex) -> None:
    atomic_write_text(artifact_path(run_dir, INDEX_PATH), json_text(index.model_dump()))


class ZarrRunIndex:
    """Single writer; a new checkpoint is indexed before any older store is removed."""

    def __init__(
        self, recorder: LocalRunRecorder, policy: ZarrCapturePolicy = DEFAULT_ZARR_POLICY
    ) -> None:
        if recorder.manifest.compile_signature is None:
            raise ValueError("Zarr captures require the run compilation signature")
        self.recorder = recorder
        self.closed = False
        self.index = ZarrIndex(
            schema_version=2,
            run_id=recorder.run_id,
            config_hash=recorder.manifest.config_hash,
            compile_signature=recorder.manifest.compile_signature,
            policy=policy,
        )
        artifact_path(recorder.run_dir, "artifacts/zarr").mkdir(exist_ok=False)
        save_index(recorder.run_dir, self.index)

    def add(self, record: CheckpointRecord | SnapshotRecord) -> None:
        if self.closed:
            raise ValueError("Zarr index is finalized")
        if record.relative_path != capture_path(record.kind, record.state_step):
            raise ValueError("capture record has an invalid relative path")
        artifact_path(self.recorder.run_dir, record.relative_path)
        previous = (
            self.index.checkpoints if isinstance(record, CheckpointRecord) else self.index.snapshots
        )
        if previous and record.state_step <= previous[-1].state_step:
            raise ValueError("capture records must advance their absolute state step")
        candidate = self.index.model_copy(deep=True)
        if isinstance(record, CheckpointRecord):
            candidate.checkpoints.append(record)
        else:
            candidate.snapshots.append(record)
        save_index(self.recorder.run_dir, candidate)
        self.index = candidate
        keep = candidate.policy.keep_last_checkpoints
        if (
            isinstance(record, CheckpointRecord)
            and keep is not None
            and len(candidate.checkpoints) > keep
        ):
            old = candidate.checkpoints[:-keep]
            for entry in old:
                shutil.rmtree(artifact_path(self.recorder.run_dir, entry.relative_path))
            candidate = candidate.model_copy(deep=True)
            candidate.checkpoints = candidate.checkpoints[-keep:]
            save_index(self.recorder.run_dir, candidate)
            self.index = candidate

    def finalize(self, *, complete: bool = True) -> None:
        if self.closed:
            raise ValueError("Zarr index already finalized")
        if complete:
            from .integrity import verify_zarr_artifacts

            report = verify_zarr_artifacts(self.recorder.run_dir)
            if not report.ok:
                raise ValueError(f"Zarr integrity verification failed: {report}")
        self.index.complete = complete
        save_index(self.recorder.run_dir, self.index)
        self.recorder.register_artifact(
            name="zarr_artifact_index",
            kind="zarr_artifact_index",
            relative_path=INDEX_PATH,
            media_type="application/json",
        )
        self.closed = True
