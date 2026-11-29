"""Host/device observations and on-disk sizes for benchmark reporting."""

from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from platform import machine, platform, processor
from threading import Event, Thread
from typing import Protocol, Self, cast

import jax
import psutil

from evolucio.persistence.local.version_info import code_version_info, environment_info


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _cpu_model() -> str:
    info = _read("/proc/cpuinfo") or ""
    return next(
        (
            line.partition(":")[2].strip()
            for line in info.splitlines()
            if line.startswith("model name")
        ),
        processor() or machine(),
    )


class BenchmarkDevice(Protocol):
    platform: str
    device_kind: str
    id: int

    def memory_stats(self) -> dict[str, int] | None: ...


def jax_settings() -> dict[str, object]:
    return cast(dict[str, object], jax.config.values)  # pyright: ignore[reportUnknownMemberType]


def environment(device: BenchmarkDevice) -> dict[str, object]:
    from os import environ

    memory = psutil.virtual_memory()
    process = psutil.Process()
    return {
        **asdict(environment_info(backend=device.platform)),
        **asdict(code_version_info()),
        "os": platform(),
        "architecture": machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": len(process.cpu_affinity())
        if hasattr(process, "cpu_affinity")
        else psutil.cpu_count(),
        "cpu_quota": _read("/sys/fs/cgroup/cpu.max"),
        "memory_limit": _read("/sys/fs/cgroup/memory.max"),
        "host_ram_bytes": memory.total,
        "host_available_bytes": memory.available,
        "device_kind": device.device_kind,
        "device_id": device.id,
        "report_dependencies": {name: version(name) for name in ("numpy", "polars", "psutil")},
        "precision": {
            "x64": jax_settings()["jax_enable_x64"],
            "matmul": jax_settings()["jax_default_matmul_precision"],
        },
        "cache": {
            "persistent_enabled": jax_settings()["jax_enable_compilation_cache"],
            "directory": jax_settings()["jax_compilation_cache_dir"],
            "min_compile_seconds": jax_settings()["jax_persistent_cache_min_compile_time_secs"],
        },
        "allocator": {
            name: environ.get(name)
            for name in (
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "XLA_FLAGS",
            )
        },
    }


def device_memory(device: BenchmarkDevice) -> dict[str, object]:
    stats = device.memory_stats() or {}
    return {
        name: {"value": value, "availability": "available" if value is not None else "unavailable"}
        for name in ("bytes_in_use", "peak_bytes_in_use", "pool_bytes", "bytes_limit")
        for value in (stats.get(name),)
    }


class HostMemory:
    sample_interval_seconds = 0.01

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.stop = Event()
        self.samples: dict[str, int] = {}
        self.peak = 0
        self.thread = Thread(target=self._sample, daemon=True)

    def mark(self, key: str) -> None:
        self.samples[key] = self.process.memory_info().rss

    def _sample(self) -> None:
        while not self.stop.wait(self.sample_interval_seconds):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self) -> Self:
        self.mark("before")
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.mark("after_finalization")
        self.stop.set()
        self.thread.join()
        self.samples["peak"] = max(self.peak, *self.samples.values())


def artifact_sizes(path: Path) -> dict[str, int]:
    """Count real compressed file bytes, grouped by canonical artifact path."""
    totals: Counter[str] = Counter()
    for entry in path.rglob("*"):
        if not entry.is_file():
            continue
        relative = entry.relative_to(path)
        parts = relative.parts
        if parts[:2] == ("artifacts", "parquet") and len(parts) >= 3:
            category = parts[2] if len(parts) > 3 else "parquet_index"
        elif parts[:2] == ("artifacts", "zarr") and len(parts) >= 3:
            category = parts[2] if len(parts) > 3 else "zarr_index"
        elif parts[:2] == ("artifacts", "analysis"):
            category = "summaries"
        elif parts[:2] == ("artifacts", "genomes"):
            category = "genomes"
        else:
            category = parts[0] if len(parts) == 1 else "other"
        totals[category] += entry.stat().st_size
    return dict(totals)
