"""Compare normalized reports only when their workloads and environments match."""

import json
from math import isfinite
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        data: dict[str, Any] = json.load(source)
    return data


def compare(baseline: Path, candidate: Path, threshold: float) -> dict[str, object]:
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("regression threshold must be finite and nonnegative")
    for path in (baseline, candidate):
        manifest = _read(path / "manifest.json")
        if manifest.get("schema_version") != 1 or manifest.get("status") != "completed":
            raise ValueError(f"Unsupported or incomplete benchmark: {path}")
    left_plan, right_plan = [_read(path / "benchmark_plan.json") for path in (baseline, candidate)]
    if left_plan != right_plan or left_plan["protocol"]["profiler"] is not None:
        raise ValueError("Incompatible workload, protocol, or profiling mode")
    left_env, right_env = [_read(path / "environment.json") for path in (baseline, candidate)]
    variable = {"git_commit", "git_dirty", "host_available_bytes"}
    incompatible = [
        key
        for key in (left_env.keys() | right_env.keys()) - variable
        if left_env.get(key) != right_env.get(key)
    ]
    if incompatible:
        raise ValueError(f"Incompatible environments: {', '.join(sorted(incompatible))}")
    left, right = [_read(path / "summary.json") for path in (baseline, candidate)]
    if left.get("schema_version") != 1 or right.get("schema_version") != 1:
        raise ValueError("Unsupported summary schema")
    changes: dict[str, dict[str, float | bool | None]] = {}
    values = {
        metric: (left["statistics"][metric]["median"], right["statistics"][metric]["median"])
        for metric in (
            "steps_per_second",
            "total_wall_seconds",
            "execution_seconds",
            "total_artifact_bytes",
        )
    }
    values["host_rss_peak"] = (left["host_rss_bytes"]["peak"], right["host_rss_bytes"]["peak"])
    values["device_peak"] = (
        left["device_memory"]["peak_bytes_in_use"]["value"],
        right["device_memory"]["peak_bytes_in_use"]["value"],
    )
    for metric, (before, after) in values.items():
        delta = None if before is None or after is None else after - before
        percent = None if delta is None or before == 0 else 100 * delta / before
        degradation = (
            None if percent is None else (-percent if metric == "steps_per_second" else percent)
        )
        changes[metric] = {
            "baseline": before,
            "candidate": after,
            "absolute_change": delta,
            "percent_change": percent,
            "regression": degradation is not None and degradation > threshold,
        }
    return {
        "schema_version": 1,
        "threshold_percent": threshold,
        "changes": changes,
        "regression": any(bool(change["regression"]) for change in changes.values()),
        "baseline_commit": left_env.get("git_commit"),
        "candidate_commit": right_env.get("git_commit"),
    }
