"""Benchmark entry points with lazy imports of measurement dependencies."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

benchmark_app = typer.Typer(
    no_args_is_help=True, help="Measure and compare simulation performance."
)
Positive = Annotated[int | None, typer.Option(min=1)]


@benchmark_app.command("run")
def benchmark_run(
    config: Path,
    mode: Literal["core", "runtime", "recorded"] = "core",
    backend: Literal["cpu", "auto", "gpu"] = "cpu",
    steps: Positive = None,
    chunk_steps: Positive = None,
    repetitions: Annotated[int, typer.Option(min=1)] = 5,
    warmup_runs: Annotated[int, typer.Option(min=1)] = 2,
    output_root: Path = Path("benchmarks"),
    max_host_bytes: Positive = None,
    max_device_bytes: Positive = None,
    max_estimated_payload_bytes: Positive = None,
    max_chunk_steps: Positive = None,
    safety_margin: Annotated[float, typer.Option(min=0, max=1)] = 0.0,
    snapshot_every: Positive = None,
    checkpoint_every: Positive = None,
    snapshot_final: bool = False,
    checkpoint_final: bool = False,
    metrics_interval: Annotated[int, typer.Option(min=1)] = 1,
    disable_persistent_cache: bool = False,
    dry_run: bool = False,
) -> None:
    """Write measurements or show the plan without dispatching JAX kernels."""
    from evolucio.benchmarking.memory import MemoryBudget
    from evolucio.benchmarking.run import Mode, Protocol, plan_metadata, preflight, run
    from evolucio.config import load_config
    from evolucio.runtime.types import RunPlan

    model = load_config(config)
    plan = RunPlan(steps or model.runtime.steps, chunk_steps or model.runtime.chunk_size)
    protocol = Protocol(
        Mode(mode),
        warmup_runs,
        repetitions,
        backend,
        disable_persistent_cache,
        metrics_interval=metrics_interval,
        snapshot_every=snapshot_every,
        checkpoint_every=checkpoint_every,
        snapshot_final=snapshot_final,
        checkpoint_final=checkpoint_final,
    )
    budget = MemoryBudget(
        max_host_bytes,
        max_device_bytes,
        max_estimated_payload_bytes,
        max_chunk_steps,
        safety_margin,
    )
    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "plan": plan_metadata(model, plan, protocol),
                    "memory": preflight(model, plan, protocol, budget),
                },
                indent=2,
            )
        )
    else:
        typer.echo(run(model, plan, protocol, budget, output_root))


@benchmark_app.command("estimate")
def benchmark_estimate(
    config: Path,
    mode: Literal["core", "runtime", "recorded"] = "core",
    backend: Literal["cpu", "auto", "gpu"] = "cpu",
    steps: Positive = None,
    chunk_steps: Positive = None,
    snapshot_every: Positive = None,
    checkpoint_every: Positive = None,
    snapshot_final: bool = False,
    checkpoint_final: bool = False,
    max_host_bytes: Positive = None,
    max_device_bytes: Positive = None,
    max_estimated_payload_bytes: Positive = None,
    max_chunk_steps: Positive = None,
    safety_margin: Annotated[float, typer.Option(min=0, max=1)] = 0.0,
) -> None:
    """Show signatures and logical sizes without compilation or execution."""
    benchmark_run(
        config,
        mode=mode,
        backend=backend,
        steps=steps,
        chunk_steps=chunk_steps,
        snapshot_every=snapshot_every,
        checkpoint_every=checkpoint_every,
        snapshot_final=snapshot_final,
        checkpoint_final=checkpoint_final,
        max_host_bytes=max_host_bytes,
        max_device_bytes=max_device_bytes,
        max_estimated_payload_bytes=max_estimated_payload_bytes,
        max_chunk_steps=max_chunk_steps,
        safety_margin=safety_margin,
        dry_run=True,
    )


@benchmark_app.command("profile")
def benchmark_profile(
    config: Path,
    mode: Literal["core", "runtime", "recorded"] = "runtime",
    backend: Literal["cpu", "auto", "gpu"] = "cpu",
    instrument: Literal["python", "jax"] = "python",
    steps: Positive = None,
    chunk_steps: Positive = None,
    max_device_bytes: Positive = None,
    snapshot_every: Positive = None,
    checkpoint_every: Positive = None,
    snapshot_final: bool = False,
    checkpoint_final: bool = False,
    metrics_interval: Annotated[int, typer.Option(min=1)] = 1,
    output_root: Path = Path("benchmarks"),
) -> None:
    """Profile a separate warmed repetition."""
    from evolucio.benchmarking.memory import MemoryBudget
    from evolucio.benchmarking.run import Mode, Protocol, run
    from evolucio.config import load_config
    from evolucio.runtime.types import RunPlan

    model = load_config(config)
    plan = RunPlan(steps or model.runtime.steps, chunk_steps or model.runtime.chunk_size)
    protocol = Protocol(
        Mode(mode),
        repetitions=1,
        backend=backend,
        profiler=instrument,
        snapshot_every=snapshot_every,
        checkpoint_every=checkpoint_every,
        snapshot_final=snapshot_final,
        checkpoint_final=checkpoint_final,
        metrics_interval=metrics_interval,
    )
    typer.echo(
        run(model, plan, protocol, MemoryBudget(max_device_bytes=max_device_bytes), output_root)
    )


@benchmark_app.command("compare")
def benchmark_compare(
    baseline: Path,
    candidate: Path,
    threshold: Annotated[float, typer.Option(min=0)] = 10.0,
) -> None:
    """Report relative changes and exit with status 1 for matched regressions."""
    from evolucio.benchmarking.compare import compare

    result = compare(baseline, candidate, threshold)
    typer.echo(json.dumps(result, indent=2))
    if result["regression"]:
        raise typer.Exit(1)


@benchmark_app.command("suite")
def benchmark_suite(
    scenarios: Path = Path("examples/benchmarks"),
    mode: Literal["core", "runtime", "recorded"] = "core",
    steps: Annotated[int, typer.Option(min=1)] = 3,
    repetitions: Annotated[int, typer.Option(min=1)] = 5,
    warmup_runs: Annotated[int, typer.Option(min=1)] = 2,
    output_root: Path = Path("benchmarks"),
    max_device_bytes: Annotated[int, typer.Option(min=1)] = 192 * 1024**2,
    disable_persistent_cache: bool = False,
) -> None:
    """Run validated scenario files in fresh CPU processes after budget checks."""
    from evolucio.benchmarking.memory import MemoryBudget
    from evolucio.benchmarking.run import Mode, Protocol, preflight
    from evolucio.config import load_config
    from evolucio.runtime.types import RunPlan

    configs = sorted(scenarios.glob("*.json"))
    if not configs:
        raise ValueError(f"No benchmark configurations in {scenarios}")
    completed = 0
    for path in configs:
        config = load_config(path)
        try:
            preflight(
                config,
                RunPlan(steps, config.runtime.chunk_size),
                Protocol(Mode(mode)),
                MemoryBudget(max_device_bytes=max_device_bytes),
            )
        except ValueError as exc:
            typer.echo(f"{path.stem} BLOCKED {exc}", err=True)
            continue
        command = [
            sys.executable,
            "-m",
            "evolucio.cli",
            "benchmark",
            "run",
            str(path),
            "--mode",
            mode,
            "--steps",
            str(steps),
            "--repetitions",
            str(repetitions),
            "--warmup-runs",
            str(warmup_runs),
            "--max-device-bytes",
            str(max_device_bytes),
            "--output-root",
            str(output_root),
        ]
        if disable_persistent_cache:
            command.append("--disable-persistent-cache")
        subprocess.run(command, check=True)
        completed += 1
    if not completed:
        raise typer.Exit(2)
