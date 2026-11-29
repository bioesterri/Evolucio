"""Compose persisted-data checks with optional remote tracking reconciliation."""

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from .evaluate import (
    COMPONENTS,
)
from .evaluate import (
    ExperimentValidationReport as ExperimentValidationReport,
)
from .evaluate import (
    evaluate_run as evaluate_persisted_run,
)
from .evaluate import (
    validate_experiment as validate_experiment,
)
from .types import ValidationLevel, ValidationReport

if TYPE_CHECKING:
    from evolucio.persistence.loaders.run_data import RunData
    from evolucio.persistence.postgres.repository import PostgresRegistry


def _reconcile_tracking(
    run_dir: Path, registry: "PostgresRegistry", tracking_uri: str
) -> tuple[bool, str]:
    from evolucio.tracking.mlflow.reconcile import reconcile_mlflow_run

    result = reconcile_mlflow_run(run_dir, registry, tracking_uri=tracking_uri)
    return result.ok, str(result)


def evaluate_run(
    run_dir: Path,
    *,
    validation_level: ValidationLevel = ValidationLevel.METADATA,
    components: Iterable[str] = COMPONENTS,
    registry: "PostgresRegistry | None" = None,
    tracking_uri: str | None = None,
    allow_partial: bool = False,
) -> "tuple[RunData | None, ValidationReport, Exception | None]":
    return evaluate_persisted_run(
        run_dir,
        validation_level=validation_level,
        components=components,
        registry=registry,
        tracking_uri=tracking_uri,
        allow_partial=allow_partial,
        reconcile_tracking=_reconcile_tracking,
    )


def validate_run(
    run_dir: Path,
    *,
    validation_level: ValidationLevel = ValidationLevel.METADATA,
    components: Iterable[str] = COMPONENTS,
    allow_partial: bool = False,
    registry: "PostgresRegistry | None" = None,
    tracking_uri: str | None = None,
) -> ValidationReport:
    return evaluate_run(
        run_dir,
        validation_level=validation_level,
        components=components,
        allow_partial=allow_partial,
        registry=registry,
        tracking_uri=tracking_uri,
    )[1]
