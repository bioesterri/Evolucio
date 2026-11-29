"""Public experiment-design API and batch execution."""

import json
from dataclasses import asdict
from pathlib import Path

from evolucio.host.timestamps import utc_now
from evolucio.persistence.local.artifacts import atomic_write_text, json_text

from .batch import run_batch
from .design_spec import CaseRole as CaseRole
from .design_spec import ComparisonMetrics as ComparisonMetrics
from .design_spec import DesignCase as DesignCase
from .design_spec import DesignRecord as DesignRecord
from .design_spec import ExperimentDesign as ExperimentDesign
from .design_spec import Hypothesis as Hypothesis
from .design_spec import Nonempty as Nonempty
from .design_spec import PairPolicy as PairPolicy
from .design_spec import ResolvedDesign as ResolvedDesign
from .design_spec import load_design as load_design
from .design_spec import plan_payload as plan_payload
from .design_spec import resolve_design as resolve_design
from .preflight import BatchPreflight
from .types import BatchResult, BatchRunResult, BatchRunSpec


def execute_design(resolved: ResolvedDesign, execution_dir: Path) -> BatchResult:
    if any(resolved.blocking_errors.values()):
        raise ValueError(str(resolved.blocking_errors))
    execution_dir.mkdir(parents=True, exist_ok=False)
    plan = plan_payload(resolved)
    plan["frozen_at_utc"] = utc_now()
    atomic_write_text(execution_dir / "experiment_design.json", json_text(plan))

    def check_preflight(view: BatchPreflight, specs: tuple[BatchRunSpec, ...]) -> None:
        if view != resolved.batch.preflight or specs != resolved.batch.specs:
            raise ValueError("batch preflight differs from frozen design")

    with (execution_dir / "attempts.jsonl").open("x", encoding="utf-8") as ledger:

        def record_attempt(result: BatchRunResult) -> None:
            ledger.write(json.dumps(asdict(result)) + "\n")
            ledger.flush()

        return run_batch(
            plan=resolved.design.batch_plan(),
            output_root=execution_dir / "runs",
            on_preflight=check_preflight,
            on_result=record_attempt,
        )
