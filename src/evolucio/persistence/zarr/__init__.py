"""Local checkpoints and analytical snapshots; device APIs are imported explicitly."""

from typing import TYPE_CHECKING

from .schemas import ZarrCapturePolicy

if TYPE_CHECKING:
    from .checkpoint import CheckpointRestore, load_checkpoint, write_checkpoint
    from .index import CheckpointRecord, SnapshotRecord, latest_checkpoint, list_snapshots
    from .integrity import ZarrArtifactVerification, verify_zarr_artifacts
    from .snapshot import load_snapshot, write_snapshot
    from .storage import CheckpointCompatibilityError, CheckpointIntegrityError

_MODULES = {
    "CheckpointRestore": ".checkpoint",
    "load_checkpoint": ".checkpoint",
    "write_checkpoint": ".checkpoint",
    "CheckpointRecord": ".index",
    "SnapshotRecord": ".index",
    "latest_checkpoint": ".index",
    "list_snapshots": ".index",
    "ZarrArtifactVerification": ".integrity",
    "verify_zarr_artifacts": ".integrity",
    "load_snapshot": ".snapshot",
    "write_snapshot": ".snapshot",
    "CheckpointCompatibilityError": ".storage",
    "CheckpointIntegrityError": ".storage",
}


def __getattr__(name: str) -> object:
    module_name = _MODULES.get(name)
    if module_name == ".checkpoint":
        from . import checkpoint as module
    elif module_name == ".index":
        from . import index as module
    elif module_name == ".integrity":
        from . import integrity as module
    elif module_name == ".snapshot":
        from . import snapshot as module
    elif module_name == ".storage":
        from . import storage as module
    else:
        raise AttributeError(name)
    return getattr(module, name)


__all__ = [
    "CheckpointCompatibilityError",
    "CheckpointIntegrityError",
    "CheckpointRecord",
    "CheckpointRestore",
    "SnapshotRecord",
    "ZarrArtifactVerification",
    "ZarrCapturePolicy",
    "latest_checkpoint",
    "list_snapshots",
    "load_checkpoint",
    "load_snapshot",
    "verify_zarr_artifacts",
    "write_checkpoint",
    "write_snapshot",
]
